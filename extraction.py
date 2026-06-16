import sys
import math
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch

# ================= 新增：关闭 YOLO 的参数严格审查 =================
import ultralytics.cfg
ultralytics.cfg.check_dict_alignment = lambda *args, **kwargs: None
sys.path.insert(0, str(Path(__file__).parent))

from ultralytics import YOLOMM


class YOLOMMFeatureExtractor:
    def __init__(self, weight_path, device=None):
        """
        weight_path: 你的 .pt 权重路径
        device: 'cuda' / 'cpu'，默认自动选择
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # 加载 YOLOMM
        self.model_wrapper = YOLOMM(weight_path)

        # ultralytics 风格通常真实 torch 模型在 .cfg
        self.model = self.model_wrapper.model
        self.model.to(self.device)
        self.model.eval()

        self.features = {}
        self.hooks = []

    def clear_features(self):
        self.features = {}

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def print_model_layers(self):
        """
        打印所有层名字和索引
        第一次运行时建议先用这个函数找你要提取的层
        """
        print("\n========== Model Named Modules ==========")
        for idx, (name, module) in enumerate(self.model.named_modules()):
            print(f"[{idx:03d}] {name}: {module.__class__.__name__}")
        print("=========================================\n")

    def register_hooks_by_indices(self, target_indices):
        """
        按层索引注册 hook
        例如 [3, 17, 20]
        注意：这里的索引必须以 print_model_layers() 的输出为准
        """
        self.remove_hooks()
        self.clear_features()

        all_modules = list(self.model.named_modules())

        for idx in target_indices:
            if idx < 0 or idx >= len(all_modules):
                print(f"[Warning] layer index out of range: {idx}")
                continue

            layer_name, module = all_modules[idx]

            def hook_fn(name):
                def fn(module, inp, out):
                    # 有些层输出可能是 tuple/list
                    if isinstance(out, (tuple, list)):
                        out = out[0]

                    if torch.is_tensor(out):
                        self.features[name] = out.detach().cpu()
                        print(f"[Hooked] {name} -> shape={tuple(out.shape)}")
                return fn

            hook = module.register_forward_hook(hook_fn(layer_name))
            self.hooks.append(hook)
            print(f"[Hook] Registered idx={idx}, name={layer_name}")

    def register_hooks_by_names(self, layer_names):
        """
        按层名称注册 hook
        比如 ['cfg.3', 'cfg.17', 'cfg.20']
        """
        self.remove_hooks()
        self.clear_features()

        named_modules = dict(self.model.named_modules())

        for layer_name in layer_names:
            if layer_name not in named_modules:
                print(f"[Warning] layer not found: {layer_name}")
                continue

            module = named_modules[layer_name]

            def hook_fn(name):
                def fn(module, inp, out):
                    if isinstance(out, (tuple, list)):
                        out = out[0]

                    if torch.is_tensor(out):
                        self.features[name] = out.detach().cpu()
                        print(f"[Hooked] {name} -> shape={tuple(out.shape)}")
                return fn

            hook = module.register_forward_hook(hook_fn(layer_name))
            self.hooks.append(hook)
            print(f"[Hook] Registered name={layer_name}")

    @staticmethod
    def load_image(path):
        if path is None:
            return None
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    @staticmethod
    def normalize_map(arr):
        arr = arr.astype(np.float32)
        arr -= arr.min()
        if arr.max() > 1e-8:
            arr /= arr.max()
        return arr

    @staticmethod
    def feature_to_heatmap(feature_tensor, mode="mean"):
        """
        feature_tensor:
            [B, C, H, W] 或 [C, H, W]
        return:
            [H, W]
        """
        if feature_tensor.ndim == 4:
            feature_tensor = feature_tensor[0]  # 取 batch=0

        if feature_tensor.ndim != 3:
            raise ValueError(f"Unsupported feature shape: {feature_tensor.shape}")

        feat = feature_tensor.numpy()  # [C, H, W]

        if mode == "mean":
            heatmap = np.mean(feat, axis=0)
        elif mode == "max":
            heatmap = np.max(feat, axis=0)
        elif mode == "l2":
            heatmap = np.sqrt(np.sum(feat ** 2, axis=0))
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        heatmap = YOLOMMFeatureExtractor.normalize_map(heatmap)
        return heatmap

    @staticmethod
    def overlay_heatmap_on_image(rgb_img, heatmap, alpha=0.45):
        """
        把 heatmap 叠加到原图上
        """
        h, w = rgb_img.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (w, h))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        overlay = cv2.addWeighted(rgb_img, 1 - alpha, heatmap_color, alpha, 0)
        return overlay

    @staticmethod
    def save_image(path, img):
        plt.figure(figsize=(8, 6))
        plt.imshow(img)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(path, bbox_inches="tight", pad_inches=0)
        plt.close()

    @staticmethod
    def save_single_map(path, fmap, cmap="jet"):
        plt.figure(figsize=(6, 6))
        plt.imshow(fmap, cmap=cmap)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(path, bbox_inches="tight", pad_inches=0)
        plt.close()

    @staticmethod
    def save_channels_grid(path, feature_tensor, max_channels=16):
        """
        1) 保留原来的总拼图
        2) 额外把每个 channel 单独保存一张
        """
        if feature_tensor.ndim == 4:
            feature_tensor = feature_tensor[0]  # [C, H, W]

        c, h, w = feature_tensor.shape
        n_show = min(c, max_channels)

        # =========================
        # 1) 先保存总拼图（和你原来一样）
        # =========================
        cols = 4
        rows = math.ceil(n_show / cols)

        plt.figure(figsize=(cols * 3, rows * 3))
        for i in range(n_show):
            plt.subplot(rows, cols, i + 1)
            fm = feature_tensor[i].numpy()
            fm = YOLOMMFeatureExtractor.normalize_map(fm)
            plt.imshow(fm, cmap="viridis")
            plt.axis("off")
            plt.title(f"ch{i}", fontsize=8)

        plt.tight_layout()
        plt.savefig(path, bbox_inches="tight", pad_inches=0.1)
        plt.close()

        # =========================
        # 2) 再单独保存每个 channel
        # =========================
        base_dir = Path(path).with_suffix("")  # 例如 model_9_channels
        base_dir.mkdir(parents=True, exist_ok=True)

        for i in range(n_show):
            fm = feature_tensor[i].numpy()
            fm = YOLOMMFeatureExtractor.normalize_map(fm)

            plt.figure(figsize=(6, 6))
            plt.imshow(fm, cmap="viridis")
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(base_dir / f"ch_{i:03d}.png", bbox_inches="tight", pad_inches=0)
            plt.close()

    def run_predict(
            self,
            rgb_path=None,
            x_path=None,
            project="feature_runs",
            name="exp",
            save_det=True,
            exist_ok=True,
            line_width=1
    ):
        """
        调用 YOLOMM 的 predict
        """
        sources = []
        if rgb_path is not None:
            sources.append(rgb_path)
        if x_path is not None:
            sources.append(x_path)

        if len(sources) == 0:
            raise ValueError("必须至少提供一个图像路径！")

        # 【关键兼容逻辑】：YOLOMM 源码强硬要求传入 2 个参数。
        # 当你的脚本运行到“单模态特征提取”时，为了防止直接崩溃，我们将单图复制一份凑齐双输入。
        if len(sources) == 1:
            print(f"[Warning] YOLOMM 严格要求双输入，当前仅提供单模态，自动复制填补空缺...")
            sources.append(sources[0])

        # 重点：直接将两个路径作为列表赋值给 source
        results = self.model_wrapper.predict(
            source=sources,
            project=project,
            name=name,
            save=save_det,
            exist_ok=exist_ok,
            line_width=line_width
        )
        return results

    def extract_and_visualize(
        self,
        rgb_path=None,
        x_path=None,
        project="feature_runs",
        name="dual_modal_features",
        save_det=True,
        exist_ok=True,
        line_width=1,
        heatmap_mode="mean",
        overlay_on="rgb"
    ):
        """
        overlay_on:
            'rgb' -> 叠加到 RGB 图
            'x'   -> 叠加到 X/红外图
        """
        save_dir = Path(project) / name
        save_dir.mkdir(parents=True, exist_ok=True)

        rgb_img = self.load_image(rgb_path) if rgb_path is not None else None
        x_img = self.load_image(x_path) if x_path is not None else None

        self.clear_features()

        # 执行预测，hook 会在 forward 时抓到特征
        results = self.run_predict(
            rgb_path=rgb_path,
            x_path=x_path,
            project=project,
            name=name,
            save_det=save_det,
            exist_ok=exist_ok,
            line_width=line_width
        )

        # 保存输入图
        if rgb_img is not None:
            self.save_image(str(save_dir / "input_rgb.png"), rgb_img)

        if x_img is not None:
            self.save_image(str(save_dir / "input_x.png"), x_img)

        # 选择叠加底图
        base_img = None
        if overlay_on == "rgb" and rgb_img is not None:
            base_img = rgb_img
        elif overlay_on == "x" and x_img is not None:
            base_img = x_img
        elif rgb_img is not None:
            base_img = rgb_img
        elif x_img is not None:
            base_img = x_img

        # 保存每层特征
        for layer_name, feat in self.features.items():
            safe_name = layer_name.replace(".", "_") if layer_name != "" else "root"

            try:
                # 有些 hook 到的可能不是 [B,C,H,W]
                if feat.ndim not in [3, 4]:
                    print(f"[Skip] {layer_name}, unsupported ndim={feat.ndim}")
                    continue

                heatmap = self.feature_to_heatmap(feat, mode=heatmap_mode)

                # 1) 热力图
                self.save_single_map(
                    str(save_dir / f"{safe_name}_heatmap.png"),
                    heatmap,
                    cmap="jet"
                )

                # 2) 热力图叠加
                if base_img is not None:
                    overlay = self.overlay_heatmap_on_image(base_img, heatmap, alpha=0.45)
                    self.save_image(str(save_dir / f"{safe_name}_overlay.png"), overlay)

                # 3) 通道图
                self.save_channels_grid(
                    str(save_dir / f"{safe_name}_channels.png"),
                    feat,
                    max_channels=16
                )

                print(f"[Saved] {layer_name}")

            except Exception as e:
                print(f"[Skip] {layer_name}, reason: {e}")

        return results


if __name__ == "__main__":
    # =========================================================
    # 【需要你填写 1】权重路径
    # 改成你的 YOLOMM best.pt 路径
    # =========================================================
    WEIGHT_PATH =r"/root/autodl-tmp/yolov11/ultralytics-yolo11-main_2/runs/train/SDI/weights/best.pt"

    # =========================================================
    # 【需要你填写 2】测试 RGB 图路径
    # 改成你的可见光图像路径
    # =========================================================
    RGB_PATH = r"/root/autodl-tmp/yolov11/M3FD_split/images/val/02641.png"
    # =========================================================
    # 【需要你填写 3】测试 X/IR 图路径
    # 改成你的红外图像路径
    # =========================================================
    X_PATH = r"/root/autodl-tmp/yolov11/M3FD_split/images_ir/val/02641.png"

    # =========================================================
    # 【需要你填写 4】输出目录
    # 所有可视化结果会保存在这里
    # =========================================================
    PROJECT_NAME = "026412"

    extractor = YOLOMMFeatureExtractor(WEIGHT_PATH)

    # =========================================================
    # 第一步：先打印模型层
    # 你第一次运行时建议打开
    # 先看清楚 YOLOMM 里各层实际 name / idx
    # =========================================================
    extractor.print_model_layers()

    # =========================================================
    # 【需要你填写 5】选择 hook 的层
    # 注意：YOLOMM 的层名未必还是 cfg.9 / cfg.11 / cfg.13
    # 必须以 print_model_layers() 输出为准
    # =========================================================
#    extractor.register_hooks_by_indices([
#        3,
#        7,
#        15
#    ])

    extractor.register_hooks_by_names([
        "cfg.22",
        "cfg.23",
        "cfg.16"
    ])

    # =========================================================
    # 双模态特征提取
    # =========================================================
    print("=== 双模态特征提取 ===")
    extractor.extract_and_visualize(
        rgb_path=RGB_PATH,
        x_path=X_PATH,
        project=PROJECT_NAME,
        name="yolomm_dual_modal_features",
        save_det=True,
        exist_ok=True,
        line_width=1,
        heatmap_mode="mean",
        overlay_on="rgb"
    )

    # =========================================================
    # 单模态 RGB 特征提取
    # =========================================================
    print("\n=== 单模态 RGB 特征提取 ===")
    extractor.extract_and_visualize(
        rgb_path=RGB_PATH,
        x_path=None,
        project=PROJECT_NAME,
        name="yolomm_single_rgb_features",
        save_det=True,
        exist_ok=True,
        line_width=1,
        heatmap_mode="mean",
        overlay_on="rgb"
    )

    # =========================================================
    # 单模态 X/IR 特征提取
    # =========================================================
    print("\n=== 单模态 X/IR 特征提取 ===")
    extractor.extract_and_visualize(
        rgb_path=None,
        x_path=X_PATH,
        project=PROJECT_NAME,
        name="yolomm_single_x_features",
        save_det=True,
        exist_ok=True,
        line_width=1,
        heatmap_mode="mean",
        overlay_on="x"
    )

    extractor.remove_hooks()
    print("\nDone.")