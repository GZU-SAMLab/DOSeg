# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
PestCamouflage文本嵌入文件生成器
基于DOSeg项目文本模型，生成图片级和类别级文本嵌入
"""

import json
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse
import os
import sys
import torch.nn.functional as F

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from ultralytics.nn.text_model import build_text_model
from ultralytics.utils import yaml_load
from ultralytics.utils.torch_utils import smart_inference_mode


@smart_inference_mode()
def generate_text_embedding(model_name, texts, batch_size=512, device='cuda'):
    """
    基于当前项目实现生成文本嵌入
    
    Args:
        model_name (str): 文本模型名称，如'mobileclip:blt'
        texts (list): 文本列表
        batch_size (int): 批处理大小，避免内存溢出
        device (str): 计算设备，'cuda'或'cpu'
    
    Returns:
        torch.Tensor: 文本嵌入张量，形状为[len(texts), 512]
    """
    print(f"正在加载文本模型: {model_name}")
    model = build_text_model(model_name, device=device)
    assert not model.training, "模型必须处于推理模式"
    
    print(f"正在处理 {len(texts)} 个文本...")
    text_tokens = model.tokenize(texts)
    
    txt_feats = []
    # 分批处理文本，避免内存溢出
    for i, text_token in enumerate(tqdm(text_tokens.split(batch_size), desc="生成文本嵌入")):
        try:
            batch_feats = model.encode_text(text_token)
            txt_feats.append(batch_feats)
            print(f"已处理批次 {i+1}/{len(text_tokens.split(batch_size))}")
        except Exception as e:
            print(f"批次 {i+1} 处理失败: {e}")
            # 如果批次失败，尝试减小批次大小
            if batch_size > 64:
                print(f"尝试减小批次大小到 {batch_size//2}")
                return generate_text_embedding(model_name, texts, batch_size//2, device)
            else:
                raise e
    
    txt_feats = torch.cat(txt_feats, dim=0)
    print(f"文本嵌入生成完成，形状: {txt_feats.shape}")
    return txt_feats.cpu()


def spherical_kmeans(embeds: torch.Tensor, k: int, max_iters: int = 30, eps: float = 1e-5):
    """
    在单位球面上执行 K-Means 聚类，使用余弦距离。

    Args:
        embeds (Tensor): [num_texts, dim] 的归一化向量集合。
        k (int): 目标中心数量。
        max_iters (int): 最大迭代次数。
        eps (float): 收敛阈值。

    Returns:
        Tuple[Tensor, Tensor]: (centers, assignments)
            centers: [min(num_texts, k), dim]
            assignments: [num_texts]，每个样本的簇索引
    """
    num_texts, dim = embeds.shape
    if num_texts == 0:
        raise ValueError("spherical_kmeans: 输入嵌入为空。")

    target_k = min(k, num_texts)

    # 简单情形：样本数不超过目标中心数，直接返回原始嵌入
    if num_texts <= k:
        assignments = torch.arange(num_texts, device=embeds.device)
        return embeds[:target_k], assignments

    # KMeans++ 初始化
    centers = []
    first_idx = torch.randint(0, num_texts, (1,), device=embeds.device).item()
    centers.append(embeds[first_idx])

    for _ in range(1, target_k):
        sims = torch.stack([torch.matmul(embeds, c) for c in centers], dim=1)
        dists = 1.0 - sims.max(dim=1).values  # 余弦距离
        dists = torch.clamp(dists, min=0.0)  # 确保非负
        dist_sum = dists.sum()
        if dist_sum < 1e-8 or torch.isinf(dist_sum) or torch.isnan(dist_sum):
            probs = torch.full_like(dists, 1.0 / num_texts)
        else:
            probs = dists / dist_sum
            probs = torch.clamp(probs, min=0.0, max=1.0)
            probs = probs / (probs.sum() + 1e-8)  # 重新归一化
        next_idx = torch.multinomial(probs, 1).item()
        centers.append(embeds[next_idx])

    centers = torch.stack(centers, dim=0)

    # 迭代优化
    assignments = torch.zeros(num_texts, dtype=torch.long, device=embeds.device)
    for _ in range(max_iters):
        sims = torch.matmul(embeds, centers.t())
        new_assign = sims.argmax(dim=1)

        if torch.equal(assignments, new_assign):
            break
        assignments = new_assign

        new_centers = []
        for cid in range(target_k):
            members = embeds[assignments == cid]
            if len(members) == 0:
                rand_idx = torch.randint(0, num_texts, (1,), device=embeds.device).item()
                new_centers.append(embeds[rand_idx])
            else:
                center = members.mean(dim=0)
                new_centers.append(F.normalize(center, dim=0))
        new_centers = torch.stack(new_centers, dim=0)

        shift = (centers - new_centers).norm(p=2, dim=1).max()
        centers = new_centers
        if shift < eps:
            break

    return centers, assignments


def aggregate_class_embeddings_multi_proto(
    texts: list,
    text_model: str,
    device: str,
    num_proto: int,
    temperature: float = 0.05,
) -> torch.Tensor:
    """
    将单个类别的多条文本聚合为 num_proto 个代表性嵌入，并按照距离加权。

    Args:
        texts (List[str]): 该类别的文本描述集合（可能存在重复）。
        text_model (str): 文本编码模型名称。
        device (str): 推理设备。
        num_proto (int): 目标原型数量。
        temperature (float): 距离权重计算时的软化系数，越小越侧重近邻。

    Returns:
        Tensor: [num_proto, embed_dim] 的类别原型集合。
    """
    unique_texts = list(dict.fromkeys(texts))
    if len(unique_texts) == 0:
        raise ValueError("aggregate_class_embeddings_multi_proto: 输入文本为空。")

    embeddings = generate_text_embedding(text_model, unique_texts, device=device)
    embeddings = F.normalize(embeddings, dim=-1)

    proto_count = min(num_proto, embeddings.shape[0])
    centers, assignments = spherical_kmeans(embeddings, proto_count)

    weighted_centers = []
    for cid in range(proto_count):
        members = embeddings[assignments == cid]
        if members.numel() == 0:
            weighted_centers.append(centers[cid])
            continue
        center = F.normalize(centers[cid], dim=0)
        cos_sim = torch.matmul(members, center)  # 越大越靠近中心
        dist = 1.0 - cos_sim
        dist = torch.clamp(dist, min=0.0)  # 确保非负
        # 使用更稳定的 softmax 计算，避免 inf/nan
        logits = -dist / temperature
        logits = torch.clamp(logits, min=-50.0, max=50.0)  # 限制范围避免溢出
        weights = torch.softmax(logits, dim=0)
        # 检查权重是否有效
        if torch.any(torch.isnan(weights)) or torch.any(torch.isinf(weights)):
            # 回退到均匀权重
            weights = torch.ones_like(weights) / len(weights)
        proto = torch.sum(weights.unsqueeze(-1) * members, dim=0)
        weighted_centers.append(F.normalize(proto, dim=0))

    centers = torch.stack(weighted_centers, dim=0)

    if centers.shape[0] < num_proto:
        padding_needed = num_proto - centers.shape[0]
        sims = torch.matmul(centers, centers.t())
        sims.fill_diagonal_(-1.0)  # 修复：使用张量的 fill_diagonal_ 方法
        farthest_idx = sims.argmax(dim=1)
        extra = centers[farthest_idx[:padding_needed]]
        centers = torch.cat([centers, extra], dim=0)

    return centers[:num_proto]


class PestCamouflageEmbeddingGenerator:
    """PestCamouflage文本嵌入生成器"""
    
    def __init__(
        self,
        text_model="mobileclip:blt",
        device='cuda',
        class_proto_num: int = 1,
        class_proto_temp: float = 0.05,
    ):
        """
        初始化文本嵌入生成器
        
        Args:
            text_model (str): 文本模型名称
            device (str): 计算设备
            class_proto_num (int): 每个类别聚合的原型数量
            class_proto_temp (float): 原型聚合的温度系数
        """
        self.text_model = text_model
        self.device = device
        self.class_proto_num = max(1, int(class_proto_num))
        self.class_proto_temp = float(class_proto_temp)
        print(f"初始化文本嵌入生成器 - 模型: {text_model}, 设备: {device}")
    
    def generate_image_embeddings(self, json_file, output_file):
        """
        生成图片级文本嵌入
        
        Args:
            json_file (str): JSON标注文件路径
            output_file (str): 输出.pt文件路径
        """
        print(f"开始生成图片级文本嵌入...")
        print(f"输入文件: {json_file}")
        print(f"输出文件: {output_file}")
        
        # 检查输入文件是否存在
        if not os.path.exists(json_file):
            raise FileNotFoundError(f"JSON文件不存在: {json_file}")
        
        # 加载JSON数据
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            print(f"成功加载JSON文件，包含 {len(data['images'])} 张图片")
        except Exception as e:
            raise Exception(f"加载JSON文件失败: {e}")
        
        # 收集所有图片的caption
        image_captions = {}
        missing_captions = 0
        
        for image_info in data["images"]:
            file_name = image_info["file_name"]
            caption = image_info.get("caption", "")
            
            if not caption.strip():
                missing_captions += 1
                print(f"警告: 图片 {file_name} 缺少caption")
                continue
                
            image_captions[file_name] = caption
        
        print(f"收集到 {len(image_captions)} 个有效caption")
        if missing_captions > 0:
            print(f"警告: {missing_captions} 个图片缺少caption")
        
        if len(image_captions) == 0:
            raise Exception("没有找到有效的caption")
        
        # 批量生成文本嵌入
        captions_list = list(image_captions.values())
        try:
            embeddings = generate_text_embedding(
                self.text_model, 
                captions_list, 
                device=self.device
            )
        except Exception as e:
            raise Exception(f"生成文本嵌入失败: {e}")
        
        # 构建文件名到嵌入的映射
        image_embeddings = {}
        for i, (file_name, caption) in enumerate(image_captions.items()):
            image_embeddings[file_name] = embeddings[i]
        
        # 保存到.pt文件
        try:
            # 确保输出目录存在
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            torch.save(image_embeddings, output_file)
            print(f"✅ 图片级文本嵌入已保存到: {output_file}")
            print(f"✅ 共生成 {len(image_embeddings)} 个图片嵌入")
            
            # 验证保存的文件
            self._verify_saved_file(output_file, len(image_embeddings))
            
        except Exception as e:
            raise Exception(f"保存文件失败: {e}")
    
    def generate_class_embeddings(self, json_file, output_file):
        """
        生成类别级文本嵌入
        
        Args:
            json_file (str): JSON标注文件路径
            output_file (str): 输出.pt文件路径
        """
        print(f"开始生成类别级文本嵌入...")
        print(f"输入文件: {json_file}")
        print(f"输出文件: {output_file}")
        
        # 检查输入文件是否存在
        if not os.path.exists(json_file):
            raise FileNotFoundError(f"JSON文件不存在: {json_file}")
        
        # 加载JSON数据
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            print(f"成功加载JSON文件，包含 {len(data['images'])} 张图片")
        except Exception as e:
            raise Exception(f"加载JSON文件失败: {e}")
        
        # 按类别聚合文本
        class_texts = {}
        processed_images = 0
        
        for image_info in data["images"]:
            category_id = self._get_category_id_from_image(image_info, data["annotations"])
            caption = image_info.get("caption", "")
            
            if category_id is None:
                print(f"警告: 图片 {image_info['file_name']} 没有找到对应的类别")
                continue
                
            if not caption.strip():
                print(f"警告: 图片 {image_info['file_name']} 缺少caption")
                continue
            
            if category_id not in class_texts:
                class_texts[category_id] = []
            class_texts[category_id].append(caption)
            processed_images += 1
        
        print(f"处理了 {processed_images} 张图片")
        print(f"发现 {len(class_texts)} 个类别")
        
        if len(class_texts) == 0:
            raise Exception("没有找到有效的类别文本")
        
        # 生成类别级嵌入
        class_embeddings = {}
        for category_id, texts in tqdm(class_texts.items(), desc="生成类别文本嵌入"):
            try:
                proto_embeddings = aggregate_class_embeddings_multi_proto(
                    texts=texts,
                    text_model=self.text_model,
                    device=self.device,
                    num_proto=self.class_proto_num,
                    temperature=self.class_proto_temp,
                )
                class_embeddings[category_id] = proto_embeddings
                print(
                    f"类别 {category_id}: {len(set(texts))} 个不同文本 -> "
                    f"{proto_embeddings.shape[0]} 个原型嵌入(距离加权)"
                )
            except Exception as e:
                print(f"警告: 类别 {category_id} 处理失败: {e}")
                continue
        
        if len(class_embeddings) == 0:
            raise Exception("没有成功生成任何类别嵌入")
        
        # 保存到.pt文件
        try:
            # 确保输出目录存在
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            torch.save(class_embeddings, output_file)
            print(f"✅ 类别级文本嵌入已保存到: {output_file}")
            print(f"✅ 共生成 {len(class_embeddings)} 个类别嵌入")
            
            # 验证保存的文件
            self._verify_saved_file(output_file, len(class_embeddings))
            
        except Exception as e:
            raise Exception(f"保存文件失败: {e}")
    
    def _get_category_id_from_image(self, image_info, annotations):
        """
        从图片信息获取类别ID
        
        Args:
            image_info (dict): 图片信息
            annotations (list): 标注列表
        
        Returns:
            int: 类别ID，如果找不到则返回None
        """
        image_id = image_info["id"]
        for ann in annotations:
            if ann["image_id"] == image_id:
                return ann["category_id"]
        return None
    
    def _verify_saved_file(self, file_path, expected_count):
        """
        验证保存的文件
        
        Args:
            file_path (str): 文件路径
            expected_count (int): 期望的数量
        """
        try:
            loaded_data = torch.load(file_path)
            actual_count = len(loaded_data)
            
            if actual_count == expected_count:
                print(f"✅ 文件验证通过: {actual_count} 个嵌入")
            else:
                print(f"⚠️  文件验证警告: 期望 {expected_count} 个，实际 {actual_count} 个")
            
            # 检查嵌入维度
            if isinstance(loaded_data, dict):
                first_key = next(iter(loaded_data))
                embedding_dim = loaded_data[first_key].shape[0]
                print(f"✅ 嵌入维度: {embedding_dim}")
                
        except Exception as e:
            print(f"❌ 文件验证失败: {e}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='PestCamouflage文本嵌入生成器')
    parser.add_argument('--json_file', type=str, required=True, help='JSON标注文件路径')
    parser.add_argument('--output_dir', type=str, required=True, help='输出目录')
    parser.add_argument('--text_model', type=str, default='mobileclip:blt', help='文本模型名称')
    parser.add_argument('--device', type=str, default='cuda', help='计算设备')
    parser.add_argument('--mode', type=str, choices=['image', 'class', 'both'], default='both', 
                       help='生成模式: image(图片级), class(类别级), both(两者)')
    parser.add_argument('--class_proto_num', type=int, default=1, help='每个类别生成的原型数量')
    parser.add_argument('--class_proto_temp', type=float, default=0.05, help='原型聚合的温度系数')
    
    args = parser.parse_args()
    
    # 创建生成器
    generator = PestCamouflageEmbeddingGenerator(
        text_model=args.text_model,
        device=args.device,
        class_proto_num=args.class_proto_num,
        class_proto_temp=args.class_proto_temp,
    )
    
    # 生成输出文件路径
    json_name = Path(args.json_file).stem
    image_output = os.path.join(args.output_dir, f"{json_name}.pt")
    class_output = os.path.join(
        args.output_dir,
        f"{json_name}_class_embedding_{args.class_proto_num}.pt"
    )
    
    try:
        if args.mode in ['image', 'both']:
            print("=" * 50)
            print("生成图片级文本嵌入")
            print("=" * 50)
            generator.generate_image_embeddings(args.json_file, image_output)
        
        if args.mode in ['class', 'both']:
            print("=" * 50)
            print("生成类别级文本嵌入")
            print("=" * 50)
            generator.generate_class_embeddings(args.json_file, class_output)
        
        print("=" * 50)
        print("✅ 所有任务完成!")
        print("=" * 50)
        
    except Exception as e:
        print(f"❌ 生成失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
