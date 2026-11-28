"""Collect the recorded experiments without changing any original result file."""

import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/tables"
WORK = OUTPUT / "provenance"

PHASES = {
    "depth_baseline_smoke": "00 小样本可学习性检查",
    "depth_baseline_v1": "01 整图深度基线",
    "viewpoint_v1": "01 初版观测角网络",
    "viewpoint_v2": "02 改版观测角网络",
    "viewpoint_oof": "02 训练集外交叉预测角度",
    "flat_vehicle_baseline": "02 常数车辆对照",
    "mean_offset_v1": "02 共享距离网络",
    "predicted_mask_audit": "02 预测实例掩码核查",
    "two_dataset_v3": "03 显式角度与门控四阶段流程",
    "aux_angle_v4": "04 训练期角度辅助监督",
    "angle_distill_v5": "05 教师蒸馏与特征亲和关系",
    "angle_distill_v6": "06 新相机方向确认",
    "realcar_transfer_v7": "07 真实数据预训练与接入试验",
    "realcar_shape_v8": "08 相对形状辅助与固定融合",
    "canonical_shape_v9": "09 坐标形状辅助头",
    "pretrained_geometry_v10": "10 冻结编码器残差",
    "height_aligned_v11": "11 真实深度标签高度校正",
    "reprojected_real_v12": "12 RGB-D联合重投影",
    "real_shape_evaluation": "12 真实扫描车辆评价",
    "kitti_real_evaluation": "12 KITTI原80帧诊断",
    "kitti_confirmation_v13": "13 KITTI新增400帧确认",
    "depth_anything_v14": "14 通用米制主干与匹配细化",
}

SKIP_NAME = re.compile(
    r"vehicles|vehicle_scores|tracks|frames|rois|members|labels|archives|metadata|"
    r"tree|checks|audit|protocol|environment|progress|completion|"
    r"verification|sources|cache_summary|cache_partial|initialization|geometry|"
    r"annotations|download|probe|sample_selection|checkpoint|input_checks|export",
    re.I,
)

METRICS = {
    "vehicle_shape_mae_m": ("车辆形状MAE", "m"),
    "vehicle_absolute_mae_m": ("车辆绝对深度MAE", "m"),
    "vehicle_mean_abs_error_m": ("车辆平均距离误差", "m"),
    "mean_depth_error_m": ("车辆平均距离误差", "m"),
    "baseline_shape_mae_m": ("基础深度车辆形状MAE", "m"),
    "train_shape_mae_m": ("训练车辆形状MAE", "m"),
    "seed_shape_mae_m": ("各随机种子车辆形状MAE", "m"),
    "shape_correlation": ("形状相关系数", "无量纲"),
    "val_shape_mae": ("验证车辆形状MAE", "m"),
    "log_mae": ("log深度MAE", "log单位"),
    "train_log_mae": ("训练log深度MAE", "log单位"),
    "rmse": ("RMSE", "m"),
    "RMSE": ("RMSE", "m"),
    "shape_mae_m": ("车辆形状MAE", "m"),
    "mean_shape_mae_m": ("车辆形状MAE／种子均值", "m"),
    "std_shape_mae_m": ("车辆形状MAE／种子标准差", "m"),
    "absolute_mae_m": ("车辆绝对深度MAE", "m"),
    "mean_distance_error_m": ("车辆平均距离误差", "m"),
    "mean_depth_mae_m": ("车辆平均距离误差", "m"),
    "normalized_shape_mae": ("归一化形状MAE", "无量纲"),
    "depth_order_accuracy": ("深度次序准确率", "比例"),
    "full_absrel": ("整图AbsRel", "比例"),
    "absrel": ("AbsRel", "比例"),
    "full_rmse_m": ("整图RMSE", "m"),
    "rmse_m": ("RMSE", "m"),
    "difference8_mae_m": ("相隔8像素深度差MAE", "m"),
    "gradient_mae_m": ("相邻深度梯度MAE", "m"),
    "flat_shape_mae_m": ("常数车辆形状MAE", "m"),
    "overall_circular_mae_deg": ("观测角圆周MAE", "°"),
    "circular_mae_deg": ("观测角圆周MAE", "°"),
    "angle_mae_deg": ("观测角MAE", "°"),
    "median_deg": ("观测角误差中位数", "°"),
    "p90_deg": ("观测角误差90分位", "°"),
    "validation_shape_mae_m": ("验证车辆形状MAE", "m"),
    "best_validation_shape_mae_m": ("历轮最佳验证车辆形状MAE", "m"),
    "best_validation_mae_m": ("最佳验证MAE", "m"),
    "initial_validation_mae_m": ("初始验证MAE", "m"),
    "validation_mae_m": ("验证MAE", "m"),
    "relative_reduction": ("相对误差下降", "比例"),
    "relative_shape_reduction": ("形状误差相对下降", "比例"),
    "difference_m": ("配对误差差值", "m"),
    "second_minus_first_m": ("第二组减第一组误差", "m"),
    "real_minus_control_shape_mae_m": ("真实融合减对照形状误差", "m"),
    "equal_track_mean_difference_m": ("轨迹等权平均误差差值", "m"),
    "improved_seeds": ("改善的随机种子数", "个"),
    "real_improved_seeds": ("真实融合改善种子数", "个"),
    "improved_tracks": ("改善轨迹数", "条"),
    "improved_images": ("改善图像数", "张"),
    "loss": ("训练损失", "源损失单位"),
    "train_loss": ("训练损失", "源损失单位"),
    "val_loss": ("验证损失", "源损失单位"),
    "full_log_mae": ("整图log深度MAE", "log单位"),
    "gradient_loss_m": ("深度梯度训练损失", "m"),
    "difference1_mae_m": ("相邻1像素深度差MAE", "m"),
    "distillation_loss": ("蒸馏损失", "源损失单位"),
    "feature_loss": ("特征蒸馏损失", "源损失单位"),
    "ground_truth_loss": ("真值监督损失", "源损失单位"),
    "auxiliary_loss": ("辅助任务损失", "源损失单位"),
    "auxiliary_relative_loss": ("相对形状辅助损失", "相对单位"),
    "angle_loss": ("角度训练损失", "源损失单位"),
    "depth_loss": ("深度训练损失", "源损失单位"),
    "difference_loss_m": ("空间深度差训练损失", "m"),
    "checkpoint_epoch": ("选择的检查点轮次", "轮"),
    "refined_shape_mae_m": ("细化后车辆形状MAE", "m"),
}

SPLITS = {
    "train": "训练", "val": "验证Scene18", "test": "左相机Scene20",
    "right": "右相机Scene20", "view15right": "右转15°相机Scene20",
    "view30right": "右转30°相机Scene20", "overcast": "阴天Scene20",
}

METHODS = {
    "teacherB": "无角度B教师", "teacherD": "真值角度D教师",
    "direct": "直接监督细化", "studentB": "B教师蒸馏学生",
    "studentD": "D教师蒸馏学生", "aux_none": "无额外数据融合",
    "aux_vkitti": "额外道路数据融合", "aux_real": "3DRealCar融合",
    "base": "原无角度学生", "none": "无额外数据融合",
    "vkitti": "额外道路数据融合", "real": "3DRealCar融合",
    "baseline": "直接监督学生", "plain": "B教师蒸馏学生",
    "angle": "D教师蒸馏学生", "ours_v12": "原ResNet18完整方案",
    "current": "原ResNet18整图深度", "vits": "DA-V2 Metric Small",
    "vitb": "DA-V2 Metric Base", "flat_car": "常数车辆对照",
    "DA_Base": "DA-V2 Metric Base",
    "mean_only_shared_distance": "仅共享距离修正",
}

WRAPPERS = {
    "results", "metrics", "stats", "seeds", "seed_std", "comparisons",
    "crop_seed_statistics", "whole_frame_seed42", "predicted_masks_seed42",
    "shape_mae_m", "summary", "shape", "counts", "history", "runs",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sources():
    listed = subprocess.run(
        ["rg", "--files", "runs", "-g", "*.json", "-g", "*.jsonl"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout.splitlines()
    result = []
    for name in listed:
        path = Path(name)
        relative = path.as_posix()
        if any(s in relative for s in (
            "automatic_shutdown/", "paper_review", "paper_before", "exports/",
            "frozen_sources/", "rgb_only_demo", "hugsim_asset_audit/", "geometry_audit/",
        )):
            continue
        result.append(path)
    return sorted(result)


def inventory():
    WORK.mkdir(parents=True, exist_ok=True)
    records = []
    for relative in sources():
        path = ROOT / relative
        if path.suffix == ".jsonl":
            lines = path.read_text(encoding="utf-8-sig").splitlines()
            values = [json.loads(s) for s in lines if s.strip()]
        else:
            values = read(path)
        sample = values[0] if isinstance(values, list) and values else values
        records.append(dict(
            path=relative.as_posix(),
            count=len(values) if isinstance(values, list) else 1,
            type=type(values).__name__,
            keys=list(sample) if isinstance(sample, dict) else [],
            bytes=path.stat().st_size,
        ))
    (WORK / "source_inventory.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    return records


def experiment_context(path):
    route = "ImageNet初始化ResNet18"
    parts = path.parts
    folder = parts[1]
    phase = PHASES.get(folder, "02 早期车辆细化")
    if folder.startswith("shape_refiner_v2_"):
        phase = "02 全局U形细化v2"
    elif folder.startswith("shape_refiner_"):
        phase = "01 局部卷积细化v1"
    stem = path.stem
    full = path.as_posix()
    condition = next((SPLITS[k] for k in SPLITS if re.search(rf"(^|[/_]){k}([/_]|$)", path.with_suffix("").as_posix())), "")
    dataset, scope = "Virtual KITTI 2", "车辆图块；具体输入掩码见来源"
    if folder.startswith("shape_refiner_"):
        scope = "128×128车辆图块／真值掩码"
    if folder == "depth_baseline_smoke":
        scope, condition = "整图／20帧可学习性检查", "训练样本拟合检查"
    if folder == "two_dataset_v3":
        scope = "128×128车辆图块／预测掩码输入"
    if folder in {"angle_distill_v5", "angle_distill_v6", "aux_angle_v4", "realcar_shape_v8", "reprojected_real_v12"}:
        scope = "128×128车辆图块／真值掩码"
    if "viewpoint" in folder:
        scope = "车辆RGB图块／角度子网络"
    if "kitti_" in folder or "/kitti_diagnostic/" in full:
        dataset, scope, condition = "真实KITTI", "预测掩码内激光点／128图块采样", "真实道路评价"
    if folder == "real_shape_evaluation":
        dataset, scope, condition = "3DRealCar", "扫描有效像素／尺度归一化", "未见真实车辆"
    if "fused" in stem or "whole_frame" in stem or "original" in stem:
        scope = "原图／真值车辆掩码"
        if folder == "two_dataset_v3":
            scope = "原图贴回／预测掩码输入"
    if "predicted" in stem:
        scope = "原图／预测车辆掩码"
    if folder == "depth_baseline_v1":
        scope = "原图／稠密深度和真值车掩码"
    if stem == "frames_test":
        scope, condition = "原图／真值车辆掩码", "左相机Scene20"
    if folder == "depth_anything_v14":
        route = "Depth Anything V2 Metric Base"
        if "/external/" in full or "/strong_evaluation/" in full:
            dataset, scope, condition = "真实KITTI", "原图／预测掩码内激光点", "固定627个车辆观测"
        elif "/dense_diagnostic/" in full:
            scope, condition = "原图／真值车辆掩码", "Scene20域内稠密诊断"
        if "/external/" in full and re.search(r"current|ours", stem):
            route = "ImageNet初始化ResNet18"
        elif "/external/" in full and "vits" in stem:
            route = "Depth Anything V2 Metric Small"
    if folder == "predicted_mask_audit":
        scope, condition = "实例分割组件／100帧", "Scene18预测掩码核查"
    match = re.search(r"seed[_-]?(42|7|123)", full)
    model = "/".join(parts[2:-1]) or folder
    if stem not in {"history", "final_analysis", "results", "summary", "complete", "eval_test", "eval_val"}:
        model += "/" + stem
    if "pretrain" in full and "vkitticontrol" not in full and (folder == "realcar_transfer_v7" or folder == "two_dataset_v3"):
        dataset, scope = "3DRealCar", "相对深度预训练／标签单位见记录"
    return dict(route=route, phase=phase, model=model, dataset=dataset,
                condition=condition, scope=scope, seed=int(match[1]) if match else None,
                epoch=None, observations=None, frames=None, independent=None,
                aggregation="源文件汇总", angle="", distance="", note="", source_unit="", metric_hint=None)


def translate_method(value):
    if value in METHODS:
        return METHODS[value]
    result = value
    for key in ("mean_only_shared_distance", "teacherB", "teacherD", "studentB", "studentD", "aux_none", "aux_vkitti", "aux_real", "direct"):
        result = re.sub(rf"(^|/){re.escape(key)}(?=_|/|$)", lambda m: m[1] + METHODS[key], result)
    result = result.replace("_preserve_mean", "／均值保持").replace("_shared_distance", "／共享距离")
    return result


def metric_name(key, tokens, ctx):
    # A nested mean/std/seed value retains the enclosing metric's physical unit.
    for ancestor in reversed(tokens[:-1]):
        if ancestor in METRICS and (key in {"mean", "std", "sample_std", "seeds", "seed_values", "values"} or tokens[-1].isdigit()):
            label, unit = METRICS[ancestor]
            suffix = "／标准差" if key in {"std", "sample_std"} else "／种子值" if key in {"seeds", "seed_values", "values"} else "／均值"
            return label + suffix, unit
    if key in METRICS:
        label, unit = METRICS[key]
        return (label + "／种子标准差" if ctx["aggregation"] == "种子标准差" else label), unit
    if key in {"seeds", "seed_values", "values"} and ctx.get("metric_hint"):
        label, unit = ctx["metric_hint"]
        return label + "／种子值", unit
    if ctx["phase"].startswith("03") and tokens[:1] == ["angle"]:
        return "观测角圆周MAE", "°"
    if key in {"mean", "std", "values"} and "crop_seed_statistics" in tokens:
        return ("车辆形状MAE" + ("／种子标准差" if key == "std" else ""), "m")
    if key in {"mean", "std", "values"} and any(t in tokens for t in ("stats", "metrics")):
        return ("车辆形状MAE" + ("／种子标准差" if key == "std" else "／种子值" if key == "values" else "／种子均值"), "m")
    if "shape_mae_m" in tokens:
        return "车辆形状MAE", "m"
    if key in {"val", "test", "right", "validation", "validation_mae", "best_val"}:
        return "验证或测试值（" + key + "）", "源记录未注明单位"
    if key in METHODS and any(t in SPLITS for t in tokens[:-1]) and int(ctx["phase"][:2]) in {8, 9, 10, 11, 12}:
        return "车辆形状MAE", "m"
    if key in {"mean", "std"}:
        return key, "源记录单位"
    if "interval" in key:
        side = "下限" if tokens[-1] == "0" else "上限" if tokens[-1] == "1" else ""
        return key + "／" + side, "m" if key.endswith("_m") else "源记录单位"
    if key.endswith("_deg"):
        return key, "°"
    if key.endswith("_m"):
        return key, "m"
    if key.endswith("_seconds"):
        return key, "s"
    if any(s in key for s in ("reduction", "gain", "accuracy", "fraction", "ratio", "absrel")):
        return key, "比例"
    if any(s in key for s in ("loss", "lr", "learning_rate", "weight", "coefficient", "strength")):
        return key, "源损失或参数单位"
    return key, "源记录单位"


def collect():
    rows, coverage = [], []

    def walk(value, tokens, context, source, history=False):
        ctx = dict(context)
        if isinstance(value, dict):
            # Individual image/vehicle observations stay in their original source files.
            if any(k in value for k in ("object_id", "sampling_grid", "point_depth_m")):
                return
            if "mean_shape_mae_m" in value:
                ctx["metric_hint"] = ("车辆形状MAE", "m")
            for field in ("seed", "epoch", "frames"):
                if isinstance(value.get(field), (int, float)):
                    ctx[field] = value[field]
            for field in ("observations", "cars", "vehicles", "crops", "views"):
                if isinstance(value.get(field), (int, float)):
                    ctx["observations"] = value[field]
                    break
            for field in ("tracks", "unique_cars", "independent_vehicles"):
                if isinstance(value.get(field), (int, float)):
                    ctx["independent"] = value[field]
                    break
            if value.get("split") in SPLITS:
                ctx["condition"] = SPLITS[value["split"]]
            if isinstance(value.get("unit"), str):
                ctx["source_unit"] = value["unit"]
            for field in ("kind", "mode", "model", "variant", "method"):
                if isinstance(value.get(field), str) and len(value[field]) < 160:
                    ctx["model"] = value[field]
                    break
            for field in ("mask", "output_resolution", "role", "averaging"):
                if isinstance(value.get(field), str):
                    ctx["note"] = (ctx["note"] + " " + value[field]).strip()
            for key, child in value.items():
                child_ctx = dict(ctx)
                if key in SPLITS:
                    child_ctx["condition"] = SPLITS[key]
                if key in {"42", "7", "123"}:
                    child_ctx["seed"] = int(key)
                    child_ctx["aggregation"] = "单随机种子"
                nested_seed = re.search(r"seed[_-]?(42|7|123)(?!\d)", key)
                if nested_seed:
                    child_ctx["seed"] = int(nested_seed[1])
                    child_ctx["aggregation"] = "单随机种子"
                if key in {"mean", "mean_shape_mae_m"}:
                    child_ctx["aggregation"] = "种子均值"
                if key in {"std", "seed_std", "std_shape_mae_m"}:
                    child_ctx["aggregation"] = "种子标准差"
                if key not in WRAPPERS and key not in METRICS and not any(t in METRICS for t in tokens) and not re.match(r"20\d\d[_-]", key) and not isinstance(child, (int, float, bool, str)) and key not in SPLITS and key not in {"42", "7", "123"}:
                    child_ctx["model"] = key
                if key in METHODS or key in {"B", "C", "D", "E", "A", "Flat"}:
                    child_ctx["model"] = key
                if key in {"current", "ours_v12"} and "/external/" in source:
                    child_ctx["route"] = "ImageNet初始化ResNet18"
                    child_ctx["aggregation"] = "三种子均值" if key == "ours_v12" else "单冻结模型"
                if key == "vits" and "/external/" in source:
                    child_ctx["route"] = "Depth Anything V2 Metric Small"
                if key in {"vits", "vitb"} and "/external/" in source:
                    child_ctx["aggregation"] = "单冻结模型"
                if source.endswith("strong_evaluation/final_analysis.json") and tokens == ["results"]:
                    child_ctx["aggregation"] = "三种子均值" if key != "flat_car" else "固定常数对照"
                if "/external/" in source or "/strong_evaluation/" in source:
                    child_ctx["observations"], child_ctx["frames"] = 627, 264
                walk(child, [*tokens, str(key)], child_ctx, source, history)
        elif isinstance(value, list):
            if value and isinstance(value[0], dict) and any(k in value[0] for k in ("frame", "track_id", "car_id", "object_id")):
                return
            for i, child in enumerate(value):
                walk(child, [*tokens, str(i)], ctx, source, history)
        elif isinstance(value, (int, float, bool)):
            key = next((k for k in reversed(tokens) if not k.isdigit()), "value")
            if key in {"seed", "epoch"} or any(t in tokens for t in ("models_sha256", "frames_test", "criteria")):
                return
            # Identification fields belong to the context columns, not performance metrics.
            if key in {"frame", "track_id", "object_id", "index"}:
                return
            if not isinstance(value, bool) and not float("-inf") < value < float("inf"):
                return
            name, unit = metric_name(key, tokens, ctx)
            if ctx["source_unit"] == "standardized" and ("mae" in key or "loss" in key):
                unit = "标准化形状单位"
            if history:
                if key.startswith(("val", "validation", "best_val")):
                    ctx["condition"] = "3DRealCar验证" if ctx["dataset"] == "3DRealCar" else "验证Scene18"
                elif "loss" in key or key.startswith("train"):
                    ctx["condition"] = "训练"
            record_type = "逐轮训练" if history else "评价结果"
            if isinstance(value, bool):
                record_type, unit, value = "实验状态", "0否／1是", int(value)
            elif any(s in key for s in ("interval", "minus", "improved", "relative_reduction", "relative_shape_reduction")) or "comparisons" in tokens:
                record_type = "配对比较与区间"
            elif any(s in key for s in ("weight", "learning_rate", "coefficient", "strength", "batch_size", "epochs")):
                record_type = "实验参数"
            elif key in {"observations", "frames", "cars", "vehicles", "points", "pairs", "tracks", "images", "crops", "views"}:
                record_type, unit = "样本数量", "个"
            # Paths keep every subgroup explicit, including distance, angle and area bins.
            group = "/".join(tokens[:-1])
            combined = ctx["model"] + " " + group + " " + source
            angle = "训练期角度／推理无角度" if any(s in combined for s in ("studentD", "warpD", "aux_real", "real_fusion")) else ctx["angle"]
            if re.search(r"teacher_?D", combined):
                angle = "教师输入真值角度"
            elif re.search(r"teacher_?B", combined):
                angle = "教师角度通道为零"
            distance = "共享距离修正" if "shared_distance" in combined or "with_offset" in combined else "均值保持" if "preserve_mean" in combined else ctx["distance"]
            rows.append(dict(
                route=ctx["route"], phase=ctx["phase"],
                model=translate_method(ctx["model"]), condition=ctx["condition"],
                metric=name, value=value, unit=unit, seed=ctx["seed"],
                record_type=record_type, dataset=ctx["dataset"], scope=ctx["scope"],
                angle=angle, distance=distance, epoch=ctx["epoch"],
                aggregation=ctx["aggregation"], observations=ctx["observations"],
                frames=ctx["frames"], independent=ctx["independent"],
                group=group, note=ctx["note"] + (" 源单位=" + ctx["source_unit"] if ctx["source_unit"] else ""), source=source,
                pointer="/" + "/".join(t.replace("~", "~0").replace("/", "~1") for t in tokens),
            ))

    for path in sources():
        filename = path.name
        full = path.as_posix()
        if filename in {"selection.json", "cached_selection.json", "sample_selection.json", "realcar_pretrain_results.json"}:
            # The pretraining results file is handled below; selection files contain raw sample labels.
            if filename != "realcar_pretrain_results.json":
                coverage.append(dict(source=full, status="原始采样清单", rows=0))
                continue
        if SKIP_NAME.search(filename) and path.suffix != ".jsonl" and path.parts[1] != "predicted_mask_audit" and filename != "frames_test.json":
            coverage.append(dict(source=full, status="原始逐车数据或辅助文件", rows=0))
            continue
        # Avoid downloaded data catalogues and cached geometry unrelated to model scores.
        if any(s in filename for s in ("available_view", "official_hf", "method_sources", "depth_policy", "public_mirror", "hq200")):
            continue
        before = len(rows)
        context = experiment_context(path)
        if path.suffix == ".jsonl":
            for i, line in enumerate((ROOT / path).read_text(encoding="utf-8-sig").splitlines()):
                if line.strip():
                    walk(json.loads(line), [str(i)], context, full, True)
        else:
            walk(read(ROOT / path), [], context, full)
        coverage.append(dict(source=full, status="已收录" if len(rows) > before else "无模型汇总数值", rows=len(rows)-before))

    rank = {"评价结果": 0, "配对比较与区间": 1, "逐轮训练": 2, "样本数量": 3, "实验参数": 4, "实验状态": 5}
    main_sources = {
        "runs/depth_anything_v14/external/final_analysis.json",
        "runs/depth_anything_v14/strong_evaluation/final_analysis.json",
    }
    rows.sort(key=lambda r: (
        0 if r["source"] in main_sources and r["record_type"] == "评价结果" else 1,
        rank[r["record_type"]], -int(r["phase"][:2]), r["route"], r["source"],
        r["epoch"] if r["record_type"] == "逐轮训练" and r["epoch"] is not None else -1,
        r["pointer"],
    ))
    for i, row in enumerate(rows, 1):
        row["id"] = i
    counts = dict(Counter(r["record_type"] for r in rows))
    payload = dict(rows=rows, counts=counts, source_files=sum(c["rows"]>0 for c in coverage), coverage=coverage)
    (WORK / "experiment_data.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    fields = ["id", *[k for k in rows[0] if k != "id"]]
    with (OUTPUT / "全部实验数据.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("COLLECTED", len(rows), counts, "sources", payload["source_files"])
    print("METRICS", Counter(r["metric"] for r in rows).most_common(30))
    verify(rows, coverage)
    return payload


def verify(rows, coverage):
    cache = {}
    for row in rows:
        source = row["source"]
        if source not in cache:
            p = ROOT / source
            cache[source] = p.read_text(encoding="utf-8-sig").splitlines() if p.suffix == ".jsonl" else read(p)
        value = cache[source]
        parts = [s.replace("~1", "/").replace("~0", "~") for s in row["pointer"].split("/")[1:]]
        if source.endswith(".jsonl"):
            value = json.loads(value[int(parts.pop(0))])
        for part in parts:
            value = value[int(part)] if isinstance(value, list) else value[part]
        assert value == row["value"], (source, row["pointer"], value, row["value"])
    core = read(ROOT / "runs/depth_anything_v14/strong_evaluation/final_analysis.json")
    for name in ("direct_preserve_mean", "aux_real_preserve_mean", "aux_real_shared_distance"):
        for metric in ("absolute_mae_m", "shape_mae_m"):
            expected = core["results"][name][metric]
            assert any(r["value"] == expected and r["pointer"] == f"/results/{name}/{metric}" for r in rows)
    proof = dict(
        verified=True, metric_rows=len(rows),
        by_route=dict(Counter(r["route"] for r in rows)),
        by_record_type=dict(Counter(r["record_type"] for r in rows)),
        by_phase=dict(Counter(r["phase"] for r in rows)),
        exact_JSON_or_JSONL_value_checks=len(rows),
        source_files=len(cache),
        source_sha256={s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest() for s in cache},
        scope="All recorded experiment-level summaries, subgroup statistics, paired analysis and epoch logs; per-pixel and per-observation raw arrays remain in their source files.",
    )
    (WORK / "extraction_verification.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding="utf-8")
    print("EVERY_METRIC_MATCHES_ORIGINAL_SOURCE", len(rows))


if __name__ == "__main__":
    inventory()
    collect()
