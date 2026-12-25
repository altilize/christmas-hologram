# Christmas Hologram

Hand-controlled 3D Christmas objects over a live webcam feed, built with Python, MediaPipe and OpenGL.

![Demo of the objects and particle transitions](docs/demo.gif)

*Effects preview rendered without a camera feed.*

## Controls

| Gesture | Action |
|---|---|
| **L shape** (thumb and index finger) | Show the box above that hand |
| **Open** the other hand | Burst the object into particles |
| **Close** the other hand | Assemble the next object |
| **Fist** with the hand holding the box | Hide the box |

The objects loop: gift, reindeer, snow globe, Christmas tree.

| Key | Action |
|---|---|
| `K` | Show or hide the box without a hand |
| `Space` | Burst or assemble |
| `M` | Toggle sound |
| `Esc` / `Q` | Quit |

## Getting started

Requires Linux, Python 3.12, a webcam and a GPU with OpenGL 3.3.

```bash
./run.sh
```

The first run creates a virtual environment and installs the dependencies.

| Option | Description |
|---|---|
| `--camera N` | Webcam index (default: 0) |
| `--video FILE` | Use a video file instead of the webcam |
| `--fullscreen` | Start in fullscreen |

## How it works

| Module | Responsibility |
|---|---|
| `hologram/camera.py` | Webcam capture and MediaPipe hand tracking on separate threads |
| `hologram/gestures.py` | Pose classification from 21 hand landmarks, and hand roles |
| `hologram/scene.py` | Animation state machine and rendering with ModernGL |
| `hologram/shaders.py` | GLSL shaders for lighting, glass, snow and 42,000 GPU particles |
| `hologram/audio.py` | Sound effects synthesised with NumPy |

Particles are sampled from the visible surface of each model and share its lighting, so objects dissolve and reassemble without a visible switch. All processing is local, and camera frames never leave the computer.

Box size, transition speed and particle count are set at the top of `hologram/scene.py`.

## Credits

- Reindeer: ["Stag" by Quaternius](https://poly.pizza/m/tQdzbZ1Cmw), CC0
- Hand tracking model: MediaPipe, Apache 2.0
- Font: Yeseva One, SIL Open Font License

License texts are in `licenses/`.
