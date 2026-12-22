# Lumen X-Ray

[**Download source ZIP · تحميل الكود**](https://github.com/mohamefayez/Lumen-XRay/archive/refs/heads/main.zip)　·　[Setup](#setup)　·　[Controls](#controls)

Pinch your thumb and index finger to draw a window in the air. Move your head or arm through it to reveal a simulated X-ray that follows your movements. Open your mouth and the jaw moves with you.

![Three views of the skull rendered by Lumen X-Ray](preview.png)

<div dir="rtl">

**جاي من تيك توك؟** اضغط على «تحميل الكود» فوق وفك الضغط. ثبّت بايثون 3.12 على ويندوز، وافتح PowerShell جوّه المجلد اللي فيه ملف <code>xray.py</code>. نفّذ الأوامر اللي تحت بالترتيب أول مرة. بعد كده افتح <code>Start.cmd</code> مباشرة.

ضم الإبهام والسبابة واسحب في الهوا عشان ترسم نافذة. حرّكها من جوّه أو غيّر حجمها من الزوايا. تقدر تستخدم الماوس برضه. العظام اللي بتشوفها مجسّمات افتراضية، والتطبيق مالوش استخدام طبي.

</div>

## Setup

Tested on 64-bit Windows with Python 3.12 and an OpenGL 3.3 graphics driver. Extract the ZIP and open PowerShell in the folder containing `xray.py`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Start.cmd
```

After setup, double-click **Start.cmd** to open the webcam. To use a local video instead, drag it onto **Start.cmd**. Video mode starts with mouse controls. Press **G** to enable gestures.

## Controls

| Action | Control |
| --- | --- |
| Draw a scan window | Pinch and drag outside an existing window, or drag with the mouse |
| Move or resize | Drag inside the window or pull a corner |
| Toggle gestures | G |
| Undo the last window | U or right-click |
| Clear all windows | C |
| Reset the scan area | R |
| Toggle fullscreen | F |
| Quit | Esc |

## How it works

OpenCV reads the video. MediaPipe tracks face, hand and body landmarks locally. ModernGL renders the skull and arm models. Only the regions inside the scan windows show the effect.

Keep the `.task` and `.npz` files alongside the Python scripts. The effect uses generic 3D models and is for visual effects only.

**Credits** · BodyParts3D, © The Database Center for Life Science licensed under [CC Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). See [CREDITS.txt](CREDITS.txt) for adaptations and model sources.
