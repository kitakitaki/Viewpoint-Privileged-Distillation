# 复现说明

Python环境：D:/Ananconda/envs/sdc-depth/python.exe。工作目录为项目根目录。实际包版本见[环境记录](environment.json)；本轮新增opencv-python-headless==4.10.0.84，官方网络使用PyTorch注意力回退，无需xFormers。

1. `python scripts/setup_depth_anything_v14.py` 获取官方代码及Small/Base米制权重。
2. `python scripts/evaluate_external_depth_v14.py vits`、`vitb`、`current` 分别生成外部基线。
3. `python scripts/prepare_depth_anything_v14.py` 缓存道路图块与冻结Base深度。
4. `python scripts/prepare_reprojected_real_v12.py --depth-model dav2-base --run-root runs/depth_anything_v14/real_preparation --data-root data/depth_anything_v14/real` 生成匹配真实辅助缓存。
5. `python scripts/train_strong_prior_v14.py` 训练所有匹配分支。已完成的分支以complete.json标记并跳过。
6. `python scripts/evaluate_strong_prior_v14.py` 评价两种距离设置、导出18个五通道分支。
7. `python scripts/predict_strong_prior_v14.py --image <RGB路径>` 运行无角度、无真值的完整推理。

默认部署固定为D学生与真实辅助分支的0.75/0.25融合，保留DA的车辆平均深度；`--mean-mode shared_distance` 使用独立按Scene18选择的距离模块。

外部模型与训练权重、源码版本均有哈希记录，不使用测试真值拟合尺度。原分辨率回填与历史128像素图块采样指标分别报告。
