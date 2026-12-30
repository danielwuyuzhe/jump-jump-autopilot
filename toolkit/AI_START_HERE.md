# AI 启动手册（给接手此工具包的 AI）

你的目标：帮助用户在这台 Windows 电脑上用其自己的微信 PC 端“跳一跳”运行这套自动助手，并逐步把它调到稳定。

## 阶段 A：只读检查
1. 阅读 README_使用说明.md、AGENTS.md、00_总控台/docs/红线与安全边界.md。
2. 运行 python verify_env.py。它会检查依赖、查找标题为“跳一跳”的可见窗口、打印客户区尺寸与像素坐标，并对当前画面做一次只读分析。若游戏在结算页，告诉用户先手动点“再玩一局”，或在确认后运行 restart_game.py。
3. 运行 python "00_总控台/integration/run_live.py" --max-jumps 1（干跑，不加 --live）。确认输出 [pre00] phase=ready、棋子/目标坐标合理、initial_score_ocr 与画面一致。若干跑失败，先检查窗口标题、是否最小化、是否被遮挡。

## 阶段 B：小步实跳
4. 提醒用户坐在电脑旁并仅用本人账号。先运行 python "00_总控台/integration/run_live.py" --live --max-jumps 5。
5. 观察输出中的 JUMP/score/support/landing error。若出现异常停止，读 90_数据与产物/failures/ 的最新 JSON 和 90_数据与产物/screenshots/runs/<run_id>/jump_*_raw.png。不要使用禁用连击保护的开关。
6. 稳定后可按用户授权分批 --max-jumps 20~50。每批结束查看最后得分；结算页才可使用 restart_game.py。

## 阶段 C：换机器/失准后的再标定
- 视觉：本项目已验证 PC 微信窗口客户区 662×1245 和本套 UI；如果尺寸不同，先只读检查 quick_vision.locate_piece / locate_target 与 score_ocr.read_score 是否匹配。不要直接实跳。
- 按压模型：模型是 press_ms = w0 + w1 * 实际位移px 的在线贝叶斯线性回归，每跳用高置信落点误差更新，异常值自动拒绝。参考 model_state.json 只在本机同分辨率同游戏版本可信。若换环境，先备份删除 model_state.json 和 combo_state.json，从先验开始少量试跳，以 landing error 的符号和量级校验；不要改 control.py 的看门狗/审批逻辑。
- 得分 OCR：模板在 90_数据与产物/digit_ocr/templates.npz；若 score_ocr 返回 None 或数值与画面不符，先修复识别，不要继续连跳。

## 常用排错
- piece_not_found：棋子被菜单/弹窗/换装/遮挡，或棋子颜色异常；先看原始帧。
- target_not_found / phase=unknown：目标形状超出当前候选规则或画面不是 READY；保存该帧并补充视觉规则，不要硬猜坐标。
- landing_not_confirmed：得分未增长或下一目标未出现，通常是没落到方块；核对失败帧的起跳前目标坐标、按下时长与落点支撑块。
- window_lost_focus/geometry_changed：不要绕过；保持窗口前台、尺寸不变后重试。
