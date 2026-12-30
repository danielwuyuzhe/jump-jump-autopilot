# 跳一跳 PC 自动助手 · 可分享工具包 v1.0

在 Windows 电脑端微信小游戏“跳一跳”中，通过**窗口截图 → 本地传统视觉定位 → U-BAC 在线贝叶斯按压模型 → 安全审批 → 模拟鼠标长按 → 落点观测与在线更新**完成全自动跳跃。

> 本项目只截取游戏窗口可见画面、在本地做 OpenCV 图像处理并模拟鼠标左键，不读写微信进程/内存/文件/协议，不修改分数，不上传任何截图或日志。请仅用于本人账号、学习与实验，并自担平台风控风险。

## 0. 最省事：桌面免安装版
运行打包好的 跳一跳自动助手.exe 即可，无需 Python/venv/pip。不同窗口尺寸会自动映射到标准坐标系识别、预测，再映射回真实窗口点击。

## 1. 环境
- Windows 10/11，Python 3.10+（本项目在 Python 3.15 验证）。
- 微信电脑版打开“跳一跳”，保持窗口可见、不要最小化。
- 已验证窗口客户区为 662×1245；其他窗口尺寸请先运行 verify_env.py，并重新标定与核对得分 OCR。

## 2. 三步开始
    python -m pip install -r requirements.txt
    python verify_env.py
    python "00_总控台/integration/run_live.py" --max-jumps 1        # 干跑：只识别不点击
    python "00_总控台/integration/run_live.py" --live --max-jumps 30

- 默认**干跑**；只有加 --live 才会真实点击。运行中按 Esc 可紧急停止，执行器看门狗保证按住不超过约 2 秒。
- 结算页可在确认 verify_env.py 识别为 menu/game_over 后运行 python "00_总控台/integration/restart_game.py"（只点游戏内绿色重玩按钮）。

## 3. 交给你的 AI
把整个文件夹交给你的 AI，并让它先读 AI_START_HERE.md 与 AGENTS.md。也可直接复制 给AI的开场提示.txt 给它。

## 4. 默认策略
- **无分数硬上限**，持续跳到会话预算或用户停止。
- **连续 15 次中心命中后，第 16 跳主动偏移为普通 +1 落点**，清零后恢复冲中心。
- 每次真实按压都经 SafetyGovernor 审批与执行器复核；失焦、越界、窗口变化、按住超时等立即停止。
- 异常退出会自动把现场写入 90_数据与产物/failures/。

## 5. 关于模型状态
附带 90_数据与产物/calibration/model_state.json 是开发机上得到的参考后验（约 press_ms = 32.98 + 2.136 × 距离px，1257 个样本）。相同电脑/分辨率/游戏版本可直接使用；换机器若出现系统性偏短/偏长，请删除该文件让模型从先验重新在线学习，或人工采集少量标定数据重标定。combo_state.json 不随包附带，首次从 0 开始。

## 6. 文件结构
- 00_总控台/integration/：capture 截屏与窗口、quick_vision 视觉、score_ocr 本地得分、run_live 主循环、restart_game、failure_lab。
- 00_总控台/contracts/jump_contracts.py：共享数据契约。
- 02_决策控制/control.py：几何规划、U-BAC 模型、按压执行器与看门狗。
- 03_安全护栏/safety.py：审批、预算、急停、审计。
- 90_数据与产物/digit_ocr/templates.npz：本地得分字形模板。
- verify_env.py：只读环境与窗口检查。
