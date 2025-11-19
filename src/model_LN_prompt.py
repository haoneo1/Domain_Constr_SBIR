import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.functional import retrieval_average_precision
import pytorch_lightning as pl

import os, json, numpy as np
import matplotlib.pyplot as plt

from src.clip import clip
from experiments.options import opts




'''文本encoder'''
PHOTO_TEMPLATES = [
    "a photo of a {}.",
    "a close-up photo of a {}.",
    "a cropped photo of a {}.",
    "a photo of the {}.",
    "a bright photo of a {}.",
]
SKETCH_TEMPLATES = [
    "a sketch of a {}.",
    "a line drawing of a {}.",
    "a black-and-white sketch of a {}.",
    "a pencil sketch of a {}.",
    "a contour drawing of a {}.",
]
def text_encoder(classnames,  clip_model, dtype='image',  photo_templates=PHOTO_TEMPLATES, sketch_templates=SKETCH_TEMPLATES):
    """
    返回:
      txt_photo: (C, D)  每类 'photo' 模板均值向量（已L2归一）
      txt_sketch: (C, D) 每类 'sketch' 模板均值向量（已L2归一）
      class_to_id: dict
    """


    C = len(classnames)

    def encode_templates(templates):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # 对每个类：多条模板 → 堆叠 → encode_text → 平均 → 归一化
        feats = []
        for cname in classnames:
            texts = [t.format(cname) for t in templates]
            # tokenize: 你的 src.clip.clip 一般带有 tokenize；没有的话请改为相应函数
            tokens = clip.tokenize(texts).to(device)
            # (num_templates, D)
            text_feat = clip_model.encode_text(tokens)
            text_feat = torch.nn.functional.normalize(text_feat, dim=1)
            proto = text_feat.mean(dim=0, keepdim=True)
            proto = torch.nn.functional.normalize(proto, dim=1)  # (1, D)
            feats.append(proto)
        return torch.cat(feats, dim=0)  # (C, D)

    
    if dtype == 'image':
            feat_txt = encode_templates(photo_templates)
    else:
            feat_txt = encode_templates(sketch_templates)
    return feat_txt
    


def freeze_model(m):
    m.requires_grad_(False)


def freeze_all_but_bn(m):
    if not isinstance(m, torch.nn.LayerNorm):
        if hasattr(m, 'weight') and m.weight is not None:
            m.weight.requires_grad_(False)
        if hasattr(m, 'bias') and m.bias is not None:
            m.bias.requires_grad_(False)

# —— 新增：AP@K（只看前K名）的辅助函数
def average_precision_at_k(scores: torch.Tensor, target: torch.Tensor, k: int) -> torch.Tensor:
    """
    scores: (G,) 越大越相关的分数（与你 distance 的符号保持一致）
    target: (G,) bool，True 表示同类
    k:      截断排名K
    返回:   AP@K（标量张量，CPU）
    """
    scores = scores.reshape(-1).cpu().float()
    target = target.reshape(-1).to(torch.bool).cpu()
    G = scores.numel()
    if G == 0:
        return torch.tensor(0.0)

    k = min(k, G)
    idx = torch.argsort(scores, descending=True)[:k]
    hits = target[idx].to(torch.float32)  # (k,)
    R = int(target.sum().item())
    if R == 0:
        return torch.tensor(0.0)

    cumsum = torch.cumsum(hits, dim=0)
    precision_at_i = cumsum / torch.arange(1, k + 1, dtype=torch.float32)
    ap_k = (precision_at_i * hits).sum() / float(min(R, k))
    return ap_k
'''文本头分类损失函数'''
# === NEW: 工具函数（构造文本原型 & CE 损失）===
def _l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    return x / x.norm(dim=dim, keepdim=True).clamp_min(eps)

def clip_text_ce_loss(features, labels, T, *, logit_scale: torch.Tensor, label_smoothing: float = 0.0):
    """
    features: (B, D) 已在 joint-embedding 空间
    labels:   (B,)   与 features 对应的类（可为 str/int/tensor）
    T:        (K, D) 对应本 batch 类顺序的文本原型
    logit_scale: 标量参数，等价于 1/τ，通常使用 learnable 的 exp(logit_scale)
    """
    # 将 labels 统一成 python list
    if torch.is_tensor(labels):
        labels_list = labels.detach().cpu().tolist()
    else:
        labels_list = list(labels)

    classes = sorted(set(labels_list))
    class_to_id = {c: i for i, c in enumerate(classes)}
    y = torch.tensor([class_to_id[c] for c in labels_list], dtype=torch.long, device=features.device)

    x = _l2_normalize(features, dim=1)                # (B, D)
    scale = logit_scale.exp().clamp(1.0, 100.0)       # 1/τ
    logits = scale * (x @ T.t())                      # (B, K)

    return F.cross_entropy(logits, y, reduction="mean", label_smoothing=label_smoothing)

class Model(pl.LightningModule):
    def __init__(self):
        super().__init__()

        self.opts = opts
        self.clip, _ = clip.load('ViT-B/32', device=self.device)
        self.clip.apply(freeze_all_but_bn)

        # Prompt Engineering
        self.sk_prompt = nn.Parameter(torch.randn(self.opts.n_prompts, self.opts.prompt_dim))
        self.img_prompt = nn.Parameter(torch.randn(self.opts.n_prompts, self.opts.prompt_dim))

        self.distance_fn = lambda x, y: 1.0 - F.cosine_similarity(x, y)
        self.loss_fn = nn.TripletMarginWithDistanceLoss(
            distance_function=self.distance_fn, margin=0.3)#之前原始是0.2

        self.best_metric = -1e3
        self._train_cache = None
        
         # === NEW: 分类损失的温度与权重 ===
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(1 / 0.07)))  # learnable, = log(1/τ)
        self.lambda_cls  = getattr(self.opts, "lambda_cls", 1)            # 分类损失权重
        self.label_smoothing = getattr(self.opts, "label_smoothing", 0.0)   # 可选标签平滑
    
    
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam([
            {'params': self.clip.parameters(), 'lr': self.opts.clip_LN_lr},
            {'params': [self.sk_prompt] + [self.img_prompt], 'lr': self.opts.prompt_lr},

            ])
        return optimizer

    def forward(self, data, dtype='image'):
        if dtype == 'image':
            feat = self.clip.encode_image(
                data, self.img_prompt.expand(data.shape[0], -1, -1))
        else:
            feat = self.clip.encode_image(
                data, self.sk_prompt.expand(data.shape[0], -1, -1))
        return feat

    # ====== 1) 每个 epoch 开始：清空缓存 ======
    def on_train_epoch_start(self):
        self._train_cache = {
            "sk_feats": [],   # 每个 batch 的 sketch 特征
            "img_feats": [],  # 每个 batch 的正样本 image 特征（作为 gallery）
            "sk_labels": [],  # sketch 的类别（list）
            "img_labels": []  # image 的类别（list，与上面对齐）
        } 
 #sk_tensor, img_tensor_1,  neg_tensor, category, img_tensor_2, sk_neg_tensor, sk_pos_tensor, 
 
    def training_step(self, batch, batch_idx):
        sk_anchor_tensor, img_anchor_tensor, img_neg_tensor, category, img_pos_tensor, sk_neg_tensor, sk_pos_tensor,= batch[:7]
        img_anchor_feat = self.forward(img_anchor_tensor, dtype='image')
        sk_anchor_feat = self.forward(sk_anchor_tensor, dtype='sketch')
        img_neg_feat = self.forward(img_neg_tensor, dtype='image')
        
        img_pos_feat = self.forward(img_pos_tensor, dtype='image')
        sk_neg_feat = self.forward(sk_neg_tensor, dtype='sketch')
        sk_pos_feat = self.forward(sk_pos_tensor, dtype='sketch')

        # 先做唯一化，并与 CE 内部保持同样次序
        if torch.is_tensor(category):
            classes = sorted(set(category.detach().cpu().tolist()))
        else:
            classes = sorted(set(list(category)))

        sk_txt = text_encoder(classes, clip_model=self.clip, dtype='sketch').to(sk_anchor_feat.device, sk_anchor_feat.dtype)
        im_txt = text_encoder(classes, clip_model=self.clip, dtype='image').to(img_anchor_feat.device, img_anchor_feat.dtype)

        

        # 计算 文本分类损失（按各自原型）
        loss_im_cls = clip_text_ce_loss(
            img_anchor_feat, category, im_txt,
            logit_scale=self.logit_scale, label_smoothing=self.label_smoothing
        )
        loss_sk_cls = clip_text_ce_loss(
            sk_anchor_feat, category, sk_txt,
            logit_scale=self.logit_scale, label_smoothing=self.label_smoothing
        )

        loss_domain = self.loss_fn(sk_anchor_feat, img_anchor_feat, img_neg_feat)#跨域的三元损失函数
        loss_sk = self.loss_fn(sk_anchor_feat, sk_pos_feat, sk_neg_feat)#跨域的三元损失函数
        loss_img = self.loss_fn(img_anchor_feat, img_pos_feat, img_neg_feat)#跨域的三元损失函数
        
        loss = loss_domain + loss_img + loss_sk + self.lambda_cls * (loss_im_cls + loss_sk_cls)
        
        #loss = loss_domain + loss_img + loss_sk
        self.log('train_loss', loss)
        '''20251017 为了生成混淆矩阵修改'''
          # === 记录到缓存（梯度图分离，放 CPU，节省显存）===
        with torch.no_grad():
            self._train_cache["sk_feats"].append(F.normalize(sk_anchor_feat.detach().float().cpu(), dim=1))
            self._train_cache["img_feats"].append(F.normalize(img_anchor_feat.detach().float().cpu(), dim=1))
            # category 可能是 tensor(int) 或 list(str/int)，统一转为 python list
            cats = category.detach().cpu().tolist() if torch.is_tensor(category) else list(category)
            self._train_cache["sk_labels"].extend(cats)
            self._train_cache["img_labels"].extend(cats)
        return loss
     # ====== 3) 每个 epoch 结束：用当轮训练的特征做混淆矩阵 ======
    def on_train_epoch_end(self):
        c = getattr(self, "_train_cache", None)
        if not c or not c["sk_feats"]:
            return

        import torch
        import torch.nn.functional as F

        # 1) 拼接并保证样本级 L2 归一化（单个样本是单位向量 => 点积=余弦相似度）
        sk = torch.cat(c["sk_feats"], dim=0).float()   # (Q, D)
        im = torch.cat(c["img_feats"], dim=0).float()  # (G, D)
        sk = F.normalize(sk, dim=1)
        im = F.normalize(im, dim=1)

        sk_y, im_y = c["sk_labels"], c["img_labels"]
        sk_classes = sorted(set(sk_y))
        im_classes = sorted(set(im_y))

        # 2) 映射到类别索引
        sk_idx = torch.tensor([sk_classes.index(k) for k in sk_y], dtype=torch.long)
        im_idx = torch.tensor([im_classes.index(k) for k in im_y], dtype=torch.long)
        Cs, Ci = len(sk_classes), len(im_classes)
        D = sk.size(1)

        # 3) 按类求“向量和”和计数（比循环切片更省内存/更快）
        ones_sk = torch.ones(sk.size(0), 1)
        ones_im = torch.ones(im.size(0), 1)

        sk_sums   = torch.zeros(Cs, D); sk_counts = torch.zeros(Cs, 1)
        im_sums   = torch.zeros(Ci, D); im_counts = torch.zeros(Ci, 1)

        sk_sums.index_add_(0, sk_idx, sk)
        sk_counts.index_add_(0, sk_idx, ones_sk)
        im_sums.index_add_(0, im_idx, im)
        im_counts.index_add_(0, im_idx, ones_im)

        # 4) 只保留本轮出现过的类（计数>0）
        sk_keep = [i for i, cnt in enumerate(sk_counts.squeeze(1).tolist()) if cnt > 0]
        im_keep = [i for i, cnt in enumerate(im_counts.squeeze(1).tolist()) if cnt > 0]
        sk_means = (sk_sums / sk_counts.clamp_min(1))[sk_keep]      # (Cs_keep, D)
        im_means = (im_sums / im_counts.clamp_min(1))[im_keep]      # (Ci_keep, D)
        sk_classes = [sk_classes[i] for i in sk_keep]
        im_classes = [im_classes[i] for i in im_keep]

        # ⚠️ 不要再对“类均值向量”做 L2 归一化，否则就不是“平均相似度”了
        # 5) 类对类平均相似度矩阵：行=图片类，列=草图类
        S = im_means @ sk_means.t()   # 形状 (len(im_classes), len(sk_classes))

        print(f"[Epoch {self.current_epoch}] Mean-sim matrix shape = {tuple(S.shape)} "
            f"(rows=image classes, cols=sketch classes)")
        # 可选：保存 CSV（轻量）
        try:
            import pandas as pd
            import numpy as np
            df = pd.DataFrame(S.numpy(), index=im_classes, columns=sk_classes)
            df.to_csv(f"mean_sim_train_epoch{self.current_epoch:03d}.csv", encoding="utf-8-sig")
            print("Saved mean similarity CSV.")
        except Exception:
            out = f"mean_sim_train_epoch{self.current_epoch:03d}.txt"
            with open(out, "w", encoding="utf-8") as f:
                f.write(",".join([""] + list(map(str, sk_classes))) + "\n")
                for r, row in enumerate(S.tolist()):
                    f.write(str(im_classes[r]) + "," + ",".join(f"{v:.6f}" for v in row) + "\n")
            print(f"Saved to {out}")

        # 清缓存
        self._train_cache = None

    
    def validation_step(self, batch, batch_idx):
        #sk_tensor, img_tensor, neg_tensor, category = batch[:4]
        sk_anchor_tensor, img_anchor_tensor, img_neg_tensor, category, img_pos_tensor, sk_neg_tensor, sk_pos_tensor,= batch[:7]
        img_anchor_feat = self.forward(img_anchor_tensor, dtype='image')
        sk_anchor_feat = self.forward(sk_anchor_tensor, dtype='sketch')
        img_neg_feat = self.forward(img_neg_tensor, dtype='image')

        loss = self.loss_fn(sk_anchor_feat, img_anchor_feat, img_neg_feat)
        self.log('val_loss', loss)
        return sk_anchor_feat, img_anchor_feat, category

    def validation_epoch_end(self, val_step_outputs):
        Len = len(val_step_outputs)
        if Len == 0:
            return
        sk_feat_all = torch.cat([val_step_outputs[i][0] for i in range(Len)])
        img_feat_all = torch.cat([val_step_outputs[i][1] for i in range(Len)])
        all_category = np.array(sum([list(val_step_outputs[i][2]) for i in range(Len)], []))
        '''混淆矩阵修改（稳健版，字符串标签）'''
        # 1) 标签（当前示例把草图与照片都用 all_category；若有真实照片侧标签，请替换 img_labels_np）
        sk_labels_np = np.asarray(all_category)   # 长度应为 Q
        img_labels_np = np.asarray(all_category)  # 长度应为 G（如果不是成对同类采样，这里需要换成真实 G 个标签）

        # 2) 归一化特征并计算相似度矩阵（统一在 CPU）
        q = torch.nn.functional.normalize(sk_feat_all, dim=1)
        g = torch.nn.functional.normalize(img_feat_all, dim=1)
        sim = (q @ g.t()).detach().cpu()          # (Q, G)

        # 3) 把字符串类别映射为 0..C-1 的整数 id
        all_classes_list = sorted(set(sk_labels_np.tolist()) | set(img_labels_np.tolist()))
        class_to_id = {c: i for i, c in enumerate(all_classes_list)}
        id_to_class = {i: c for c, i in class_to_id.items()}
        C = len(all_classes_list)

        sk_labels_t  = torch.tensor([class_to_id[c] for c in sk_labels_np], dtype=torch.long)  # (Q,)
        img_labels_t = torch.tensor([class_to_id[c] for c in img_labels_np], dtype=torch.long) # (G,)

        # 4) 安全检查：标签长度与特征数量一致
        assert sk_labels_t.numel() == sim.size(0), f"len(sk_labels)={sk_labels_t.numel()} != Q={sim.size(0)}"
        assert img_labels_t.numel() == sim.size(1), f"len(img_labels)={img_labels_t.numel()} != G={sim.size(1)}"

        # ---------- A) Top-1 预测混淆矩阵 ----------
        # 对每个草图，取最相似的照片索引 -> 预测照片类
        pred_g_idx = sim.argmax(dim=1)            # (Q,)
        pred_ids   = img_labels_t[pred_g_idx]     # (Q,)  0..C-1

        # 统计混淆矩阵（行=草图真类，列=预测照片类）
        cm_top1 = torch.zeros(C, C, dtype=torch.long)
        # 等价于 for 循环：利用 index_put_ 做累加
        cm_top1.index_put_((sk_labels_t, pred_ids), torch.ones_like(sk_labels_t), accumulate=True)

        # 行归一化（可选）
        cm_top1_row = cm_top1.float() / cm_top1.sum(dim=1, keepdim=True).clamp_min(1)

        
        print("Top-1 Confusion Matrix (counts):\n", cm_top1)
        print("Top-1 Confusion Matrix (row-normalized):\n", cm_top1_row)

        # ---------- B) 类对“平均相似度”矩阵 ----------
        sim_mat = torch.zeros(C, C, dtype=torch.float32)
        for i in range(C):
            q_mask = (sk_labels_t == i)
            if not q_mask.any():
                continue
            q_sub = sim[q_mask]                  # (#Qi, G)
            for j in range(C):
                g_mask = (img_labels_t == j)
                if not g_mask.any():
                    continue
                sim_mat[i, j] = q_sub[:, g_mask].mean()

        print("Class-Pair Mean Similarity Matrix:\n", sim_mat)

        # ====== 保存与作图（在你已有的 cm_top1, cm_top1_row, sim_mat, id_to_class, C 之后调用） ======
        # 根目录：默认放在 logger 的目录下；也可以自己指定 self.save_root = "your/path"
        save_root = getattr(self, "save_root", None)
        if save_root is None:
            save_root = os.path.join(getattr(self.logger, "log_dir", "."), "eval_artifacts")
            self.save_root = save_root

        epoch_dir = os.path.join(save_root, f"epoch_{getattr(self, 'current_epoch', 0):04d}")
        cm_dir    = os.path.join(epoch_dir, "confusion_matrix")      # 混淆矩阵分类保存
        sim_dir   = os.path.join(epoch_dir, "class_similarity")      # 类对平均相似度分类保存
        os.makedirs(cm_dir, exist_ok=True)
        os.makedirs(sim_dir, exist_ok=True)

        # 标签索引 <-> 类名 映射存下来
        labels = [id_to_class[i] for i in range(C)]
        with open(os.path.join(epoch_dir, "labels.json"), "w", encoding="utf-8") as f:
            json.dump({"id_to_class": {int(i): labels[i] for i in range(C)}}, f, ensure_ascii=False, indent=2)

        # 转 numpy
        cm_counts_np = cm_top1.detach().cpu().numpy()
        cm_row_np    = cm_top1_row.detach().cpu().numpy()
        sim_mat_np   = sim_mat.detach().cpu().numpy()

        # 1) 保存为 .npy
        np.save(os.path.join(cm_dir,  "top1_counts.npy"), cm_counts_np)
        np.save(os.path.join(cm_dir,  "top1_row.npy"),    cm_row_np)
        np.save(os.path.join(sim_dir, "mean_similarity.npy"), sim_mat_np)

        # 2) 保存为 .csv（带行列标签；若无 pandas 会降级为纯矩阵）
        try:
            import pandas as pd
            idx = labels
            pd.DataFrame(cm_counts_np, index=idx, columns=idx).to_csv(os.path.join(cm_dir, "top1_counts.csv"), encoding="utf-8-sig")
            pd.DataFrame(cm_row_np,    index=idx, columns=idx).to_csv(os.path.join(cm_dir, "top1_row.csv"),    encoding="utf-8-sig")
            pd.DataFrame(sim_mat_np,   index=idx, columns=idx).to_csv(os.path.join(sim_dir, "mean_similarity.csv"), encoding="utf-8-sig")
        except Exception:
            np.savetxt(os.path.join(cm_dir, "top1_counts.csv"), cm_counts_np, delimiter=",", fmt="%.6g")
            np.savetxt(os.path.join(cm_dir, "top1_row.csv"),    cm_row_np,    delimiter=",", fmt="%.6g")
            np.savetxt(os.path.join(sim_dir, "mean_similarity.csv"), sim_mat_np, delimiter=",", fmt="%.6g")

        # 3) 画热力图（分别保存到各自文件夹）
        def plot_heatmap(mat, labels, title, save_path, annotate=False):
            # 根据类别数动态调整画布尺寸，避免标签拥挤
            H = max(5, 0.35 * len(labels))
            W = max(6, 0.35 * len(labels))
            fig, ax = plt.subplots(figsize=(W, H))
            im = ax.imshow(mat, aspect='auto')      # 默认 colormap；不额外指定颜色
            ax.set_title(title)
            ax.set_xticks(range(len(labels)))
            ax.set_yticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=90, fontsize=8)
            ax.set_yticklabels(labels, fontsize=8)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            if annotate and len(labels) <= 50:      # 类别太多就不要写数值了
                for i in range(mat.shape[0]):
                    for j in range(mat.shape[1]):
                        ax.text(j, i, f"{mat[i, j]:.2f}", ha='center', va='center', fontsize=6)
            fig.tight_layout()
            fig.savefig(save_path, dpi=200, bbox_inches='tight')
            plt.close(fig)

        plot_heatmap(cm_counts_np, labels, "Top-1 Confusion (counts)",
                    os.path.join(cm_dir, "top1_counts.png"), annotate=False)
        plot_heatmap(cm_row_np,    labels, "Top-1 Confusion (row-normalized)",
                    os.path.join(cm_dir, "top1_row.png"), annotate=False)
        plot_heatmap(sim_mat_np,   labels, "Class-Pair Mean Similarity",
                    os.path.join(sim_dir, "mean_similarity.png"), annotate=False)

        print(f"[Saved] Confusion & similarity artifacts under: {epoch_dir}")



        '''原有的map@all的算法'''
        # ## mAP category-level SBIR Metrics
        # gallery = img_feat_all
        # ap = torch.zeros(len(sk_feat_all))
        # for idx, sk_feat in enumerate(sk_feat_all):
        #     category = all_category[idx]
        #     distance = -1*self.distance_fn(sk_feat.unsqueeze(0), gallery)
        #     target = torch.zeros(len(gallery), dtype=torch.bool)
        #     target[np.where(all_category == category)] = True
        #     ap[idx] = retrieval_average_precision(distance.cpu(), target.cpu())
        
        # mAP = torch.mean(ap)
        # self.log('mAP', mAP)
        # if self.global_step > 0:
        #     self.best_metric = self.best_metric if  (self.best_metric > mAP.item()) else mAP.item()
        # print ('mAP: {}, Best mAP: {}'.format(mAP.item(), self.best_metric))
        
        '''计算 map@200 和 map@all的算法'''
        K = 200
        gallery = img_feat_all

        ap_all  = torch.zeros(len(sk_feat_all), dtype=torch.float32)  # 原来的 AP（@all）
        ap_200  = torch.zeros(len(sk_feat_all), dtype=torch.float32)  # 新增的 AP@200

        for idx, sk_feat in enumerate(sk_feat_all):
            category = all_category[idx]

            # 与你原逻辑保持一致：distance 是 -(1-cos)，数值越大越相关
            scores = -1.0 * self.distance_fn(sk_feat.unsqueeze(0), gallery).squeeze(0)  # (G,)

            # 构造该查询的正样本掩码（同类为 True）
            target = torch.zeros(len(gallery), dtype=torch.bool)
            target[np.where(all_category == category)] = True  # 与你原实现一致

            # AP@all（沿用你已有的函数）
            ap_all[idx] = retrieval_average_precision(scores.cpu(), target.cpu())

            # AP@200（新增）
            ap_200[idx] = average_precision_at_k(scores, target, k=K)
    
            # 聚合：mAP@all & mAP@200
        mAP_all = ap_all.mean()
        mAP_200 = ap_200.mean()

            # 日志与打印
        self.log('mAP@all', mAP_all, prog_bar=True)
        self.log(f'mAP@{K}', mAP_200, prog_bar=True)

            # 分别维护最佳值（避免覆盖）
        if not hasattr(self, "best_metric_all"):
                self.best_metric_all = float("-inf")
        if not hasattr(self, "best_metric_200"):
            self.best_metric_200 = float("-inf")

        if self.global_step > 0:
                self.best_metric_all = max(self.best_metric_all, mAP_all.item())
                self.best_metric_200 = max(self.best_metric_200, mAP_200.item())

        print(f"mAP@all: {mAP_all.item():.6f}, Best: {self.best_metric_all:.6f} | "
                f"mAP@{K}: {mAP_200.item():.6f}, Best: {self.best_metric_200:.6f}")
        
                # === NEW: 逐步保存 mAP 结果 ===
        import csv

        # 0) 目录准备（沿用你上面的 save_root/epoch_dir）
        hist_dir = os.path.join(save_root, "history")
        os.makedirs(hist_dir, exist_ok=True)

        # 1) 每个 epoch 的整体历史（追加写入）
        hist_path = os.path.join(hist_dir, "map_history.csv")
        write_header = not os.path.exists(hist_path)
        with open(hist_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(["epoch", "mAP@all", f"mAP@{K}"])
            w.writerow([int(getattr(self, "current_epoch", 0)),
                        float(mAP_all.item()), float(mAP_200.item())])

        # 2) 每个查询（sketch）的 AP 结果（本 epoch 全量）
        #    字段：epoch, query_idx, label, AP_all, AP_K
        per_query_csv = os.path.join(epoch_dir, f"per_query_map_K{K}.csv")
        with open(per_query_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "query_idx", "label", "AP@all", f"AP@{K}"])
            for i in range(len(sk_feat_all)):
                w.writerow([
                    int(getattr(self, "current_epoch", 0)),
                    int(i),
                    str(all_category[i]),
                    float(ap_all[i].item()),
                    float(ap_200[i].item()),
                ])

        # 3) 每个类别的平均 AP（按照 per-query 聚合）
        #    这里不依赖 pandas，直接用纯 Python 统计
        from collections import defaultdict
        bucket_all = defaultdict(list)
        bucket_k   = defaultdict(list)
        for i in range(len(sk_feat_all)):
            label = str(all_category[i])
            bucket_all[label].append(float(ap_all[i].item()))
            bucket_k[label].append(float(ap_200[i].item()))

        per_class_csv = os.path.join(epoch_dir, f"per_class_map_K{K}.csv")
        with open(per_class_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "class", "AP@all_mean", f"AP@{K}_mean", "num_queries"])
            for cls in sorted(bucket_all.keys()):
                vals_all = bucket_all[cls]
                vals_k   = bucket_k[cls]
                w.writerow([
                    int(getattr(self, "current_epoch", 0)),
                    cls,
                    float(sum(vals_all) / max(1, len(vals_all))),
                    float(sum(vals_k)   / max(1, len(vals_k))),
                    int(len(vals_all)),
                ])

        # 4) （可选）保存每个查询的 Top-10 预测类，便于误差分析
        #    取消注释则会生成一个 JSONL 文件，每行一个查询的top-k类别列表。
        #    注意：这可能文件较大（每epoch一份），按需开启。
        """
        import json
        topk = 10
        # 准备图片侧标签 -> 类名的映射
        all_classes_list = sorted(set(sk_labels_np.tolist()) | set(img_labels_np.tolist()))
        class_to_id = {c: i for i, c in enumerate(all_classes_list)}
        id_to_class = {i: c for c, i in class_to_id.items()}
        # 排序索引（desc）: 对每个查询取topk检索结果的列索引
        ranks = torch.argsort(sim, dim=1, descending=True)[:, :topk]  # (Q, topk)
        topk_jsonl = os.path.join(epoch_dir, f"per_query_top{topk}.jsonl")
        with open(topk_jsonl, "w", encoding="utf-8") as f:
            for i in range(sim.size(0)):
                # 将列索引转为类别名（来自 img_labels_np）
                pred_classes = [ str(img_labels_np[idx]) for idx in ranks[i].tolist() ]
                rec = {
                    "epoch": int(getattr(self, "current_epoch", 0)),
                    "query_idx": int(i),
                    "label": str(all_category[i]),
                    "topk_pred_classes": pred_classes
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        """
