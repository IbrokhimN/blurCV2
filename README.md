<div align="center">
  <h1>blurCV2</h1>
  <p>Real-time multi-face blurring & zone-based face masking using MediaPipe and OpenCV</p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/Library-OpenCV-orange?logo=opencv&logoColor=white" alt="OpenCV">
    <img src="https://img.shields.io/badge/Library-MediaPipe-cyan?logo=mediapipe&logoColor=white" alt="MediaPipe">
    <img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License">
    <img src="https://img.shields.io/badge/Status-Active-brightgreen" alt="Status">
  </p>
</div>

---

## 🔹 About

**blurCV2** is a real-time face processing tool that allows you to blur faces dynamically, with support for multiple faces, zone-specific masking (eyes, mouth, nose, or entire face), and different types of blur effects. Perfect for privacy-focused applications, streaming, or experimental computer vision projects.

---

## 🔹 Features

- Real-time face detection with **MediaPipe Face Mesh**
- Multi-face support
- Zone-based face blurring: `all`, `eyes`, `mouth`, `nose`
- Multiple blur types: `gaussian`, `pixelate`, `mosaic`, `blackout`
- Adjustable blur strength
- Optional landmark visualization (dots on face)
- Smooth FPS calculation and on-screen interface
- Hotkeys for control:
  - `SPACE` - toggle blur on/off  
  - `1/2` - increase/decrease blur strength  
  - `T` - cycle blur type  
  - `P` - cycle zone  
  - `L` - toggle landmark points  
  - `ESC` - exit

---


## 🔹 Usage

```bash
python3 fuzfacev2.py
```

* The application opens your webcam.
* Faces detected in real-time will be blurred according to settings.
* Use hotkeys to adjust blur and zones dynamically.

---

## 🔹 License

This project is licensed under the **MIT License**.
Feel free to use, modify, and distribute.

