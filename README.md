# Unitree Go2 · MuJoCo WASM + ONNX AI Simulator

Mô phỏng robot chó **Unitree Go2** chạy 100% trên trình duyệt với vật lý thực **MuJoCo WASM** (`@mujoco/mujoco`), mạng AI điều khiển **ONNX Runtime Web** (`onnxruntime-web`), và đồ họa PBR **Three.js**, tối ưu cảm ứng điện thoại (Portrait & Landscape) lẫn Desktop.

## Điều khiển
- **Điện thoại:** Joystick ảo góc dưới trái để tiến/lùi/đi ngang; nút `↺`/`↻` để xoay; `⚡ Đẩy` để thử khả năng giữ thăng bằng; `⟲ Reset` để đặt lại.
- **Máy tính:** `W/A/S/D` di chuyển, `Q/E` xoay hướng, `Space` đẩy ngang, `R` reset.
- **Thanh công cụ:** Đổi góc nhìn (`Iso` / `Cạnh` / `Trước` / `Trên`), đổi chế độ (`AI ONNX` / `Đứng PD` / `Thả lỏng 0-Torque`), đổi sân (`Sân phẳng` / `Có dốc`).

## Chạy cục bộ
```bash
npm install
npm run dev
```

## Build production
```bash
npm run build
```
