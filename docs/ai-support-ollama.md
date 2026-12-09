# AI support with Ollama: a walk-through for Windows and macOS

[AI support](ai-support.md) lets a vision model label a project for you. This
page goes through one way of setting it up, from a machine that has
Seg-Studio and no model server to a finished run: Ollama as the model server,
on the same machine as Seg-Studio. It is an example and not the only way. The
other model servers, a server on another machine and the MCP bridge itself
are in [AI support and the MCP bridge](ai-support.md).

Ollama and the model are separate software. Seg-Studio ships neither, and
which model you run is your choice. Each has its own licence: read Ollama's,
and the model's (`ollama show <model> --license`), against the use you have
in mind.

## What the steps were checked on

| | Windows | macOS |
|---|---|---|
| Machine | Windows 11, NVIDIA GPU with 24 GB of memory | macOS 26, Apple silicon with 64 GB of memory |
| Ollama | 0.40.11 | 0.32.14 |
| Model | `gemma4:26b` | `gemma4:26b` |
| Model: download | 18 GB | 18 GB |
| Model: memory while loaded | 19 GB, all on the GPU | 21 GB, in the panel's run and in the chat page |
| Project | The tutorial sample (`samples/seg-studio-tutorial.zip`): 38 images, one of them labelled by hand | The same |

`ollama ps` lists this model at about 1 GB on both machines, which is not
what it takes. The memory above is the GPU's use (`nvidia-smi`) on Windows,
and the memory the model's process holds (`vmmap --summary`) on macOS.

Any model that passes the check in step 2 is used the same way. A smaller
model fits a smaller machine but may not get as far: in the same check on
macOS, a model of about 9 billion parameters kept reading the state of the
project and labelled nothing.

## Before you start

- **Seg-Studio is installed and starts** ([Installation in detail](install.md)).
  Nothing is added to it for this page: the MCP library the panel uses is
  part of the install.
- **A project with some images labelled by hand and others not yet.** The
  model takes the labelled images as its examples.
- **An internet connection for the downloads**: Ollama, the model and, on
  macOS, the SAM checkpoints the first time they are used. The labelling
  itself runs on the machine. With Ollama on the same machine and a model
  that runs on it, your images do not leave it. A model that Ollama hands on
  to a cloud service (its `cloud` models) receives them: see
  [What the model is told about your data](ai-support.md#what-the-model-is-told-about-your-data).

## 1. Install Ollama

Download the installer from <https://ollama.com/download> and install it the
way Ollama describes for [Windows](https://docs.ollama.com/windows) or
[macOS](https://docs.ollama.com/macos). From then on it runs in the
background and answers at `http://127.0.0.1:11434`, which is where Seg-Studio
looks for it.

Check it in a new terminal (Command Prompt or PowerShell on Windows, Terminal
on macOS):

```
ollama --version
```

Then open `http://127.0.0.1:11434` in a browser. The page says
`Ollama is running`.

## 2. Get a model that sees images and calls tools

```
ollama pull gemma4:26b
```

It is an 18 GB download, under the same name on Windows and on Apple
silicon. Its `-mlx` build, `gemma4:26b-mlx`, does not take images: `vision`
is missing from its list below, and it cannot label. Then look at what the
model can do:

```
ollama show gemma4:26b
```

```
  Capabilities
    completion
    vision
    tools
    thinking
```

`vision` and `tools` must both be in that list. A model without either
cannot label. The panel lists it all the same, because it lists every model
Ollama holds (`ollama list` prints the same names).

## 3. Open the AI support panel

1. Start Seg-Studio (`start-windows.bat`, or `bash start-macos.sh`).
2. Open the project on the **Annotate** screen and press **AI** at the foot of
   the tool column.
3. The top of the panel reads **Ollama**, and the list beside it holds the
   models from step 2. Nothing was set up for this: with nothing configured,
   Seg-Studio looks for Ollama on its own machine. Choose your model in the
   list. Seg-Studio remembers it.

## 4. Start a run

1. Press **Start labelling**. The run labels the images nobody has
   labelled, the way the images you labelled show. The panel's title bar
   changes to **▶ Working**.
2. On the first run in a project, the model rehearses on images you labelled
   and settles the zoom at which it finds your objects. No mask is saved
   during this; the zoom it settles on is kept for the project, and later
   runs reuse it. In the macOS check it took about a minute, the download of
   the SAM checkpoints included. The panel also says that gemma4:26b gives
   the corners of its boxes y first, `[y0, x0, y1, x1]`, and that the run
   asks for them that way and reads them back. That is expected; there is
   nothing to do.
3. The panel then asks whether to go ahead, with the number of images left
   and an estimate (37 images and about 6 minutes in the macOS check). Press
   **Proceed at ...**. With no answer for 20 minutes the run ends and nothing
   is labelled. A project labelled as a scattering of small marks has no
   rehearsal and asks with a plain **Proceed**; the User Guide describes
   both.
4. It goes through the unlabelled images one at a time. A mask it writes
   shows in the image list. An image on which it writes nothing, or whose
   masks it is unsure about, gets a **Review** flag for you to look at. In
   the macOS check the 37 images took about 5 minutes: masks on 18 of them, a
   flag on the other 19. The whole run, rehearsal included, took about six
   and a half minutes and ended by itself with a summary of what it did.
5. **Stop** ends the run at the end of the step it is in. While the model is
   answering, that is when its answer arrives (a few seconds in the macOS
   check).

What the run wrote is recorded as the AI's work, and it does not replace a
mask a person drew. Every control of the panel is described in the
[User Guide](user-guide.md#ai-support-panel).

## 5. The same model in the chat page (optional)

`scripts/examples/qwen_mcp_chat.py` is a small chat page over the same
bridge: you type, the model answers and uses Seg-Studio's tools, and each
tool call is shown. It is an example and not part of the product. It has no
login, it listens on this machine only, and its bridge may write to any
project ([SECURITY.md](../SECURITY.md#the-example-chat-page)).

With Seg-Studio running, open another terminal in the Seg-Studio folder.

Windows:

```
.venv-windows\Scripts\python.exe scripts\examples\qwen_mcp_chat.py --backend ollama --model gemma4:26b --lang en
```

macOS:

```
.venv-macos/bin/python scripts/examples/qwen_mcp_chat.py --backend ollama --model gemma4:26b --lang en
```

The terminal stays quiet until you send something. Open
`http://127.0.0.1:8765`. The top of the page names the model and
`ollama · http://127.0.0.1:11434`. Start with something that only reads, and
name the project (put your project's name in place of `my-project`):

> Project my-project: count the images that have no label yet. Do not write
> anything.

In the checks the model answered with the number after one tool call. Stop
the page with `Ctrl+C` in its terminal. Without `--lang en` the page and the
model's replies are in Japanese.

## When a step does not go as written

| What you see | What to do |
|---|---|
| The panel's model list is empty | The panel says what went wrong (Ollama not running, or running with no model) and what to do, with the address it asked. Check that `http://127.0.0.1:11434` says `Ollama is running` and that `ollama list` names a model, both on the machine that runs Seg-Studio |
| The run keeps reading the state of the project and labels nothing | The model is not up to the job. Press **Stop** and choose a larger model |
| The first answer is a long time coming | Ollama is loading the model. `ollama ps` shows what is loaded, how much memory it takes and whether it is on the GPU (`100% GPU`) |
| Ollama is on another machine | That is set on the machine that runs Seg-Studio, not in the panel: [AI support, section A](ai-support.md#a-the-ai-support-panel) |

Ollama's own chat window and `ollama run` talk to the model directly;
Seg-Studio's tools are not connected to them (checked with Ollama 0.33.3). To
have a model work on a project, use the panel, the chat page above, or an MCP
client of your own
([AI support, section B](ai-support.md#b-your-own-mcp-client)).
