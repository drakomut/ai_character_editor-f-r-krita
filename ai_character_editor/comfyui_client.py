"""
ComfyUI HTTP API Client
Handles upload, queuing, polling, and downloading of generated images.

AI Diffusion integration:
  Call ComfyUIClient.from_ai_diffusion() to auto-detect the ComfyUI
  server that Krita AI Diffusion is already managing.
"""
import json
import urllib.request
import urllib.parse
import urllib.error
import time
import os
import tempfile
import uuid


def detect_ai_diffusion():
    """
    Try to find the ComfyUI URL from the Krita AI Diffusion plugin.
    Returns (host, port) or None if AI Diffusion is not active.
    """
    # Method 1: import ai_diffusion root singleton
    try:
        from ai_diffusion import root as ai_root
        # root.server or root.connection.url
        server = getattr(ai_root, "server", None)
        if server:
            url = getattr(server, "url", None) or getattr(server, "address", None)
            if url:
                url = str(url).rstrip("/")
                # parse host:port out of http://host:port
                url = url.replace("http://", "").replace("https://", "")
                host, _, port = url.partition(":")
                return host or "127.0.0.1", int(port) if port else 8188
    except Exception:
        pass

    # Method 2: read AI Diffusion's settings file
    candidates = [
        os.path.expanduser("~/.local/share/krita/ai_diffusion/settings.json"),
        os.path.join(os.getenv("APPDATA", ""), "krita", "ai_diffusion", "settings.json"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                url = (
                    data.get("server_url")
                    or data.get("comfyui_url")
                    or data.get("url", "")
                )
                if url:
                    url = str(url).replace("http://", "").rstrip("/")
                    host, _, port = url.partition(":")
                    return host or "127.0.0.1", int(port) if port else 8188
            except Exception:
                pass

    # Method 3: just try the default port — AI Diffusion almost always uses 8188
    return None


class ComfyUIClient:
    def __init__(self, host="127.0.0.1", port=8188):
        self.base_url = f"http://{host}:{port}"
        self.client_id = str(uuid.uuid4())

    @classmethod
    def from_ai_diffusion(cls):
        """Create a client reusing AI Diffusion's ComfyUI server."""
        result = detect_ai_diffusion()
        if result:
            host, port = result
            return cls(host=host, port=port), True
        # Fall back to default
        return cls(), False

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def is_connected(self, timeout=3):
        try:
            req = urllib.request.Request(f"{self.base_url}/system_stats")
            with urllib.request.urlopen(req, timeout=timeout):
                return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Model discovery
    # ------------------------------------------------------------------

    def get_available_models(self):
        """Return list of checkpoint filenames known to ComfyUI."""
        try:
            url = f"{self.base_url}/object_info/CheckpointLoaderSimple"
            with urllib.request.urlopen(url, timeout=5) as resp:
                data = json.loads(resp.read())
            return data["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0]
        except Exception:
            return []

    def get_controlnet_models(self):
        """Return list of ControlNet model filenames."""
        try:
            url = f"{self.base_url}/object_info/ControlNetLoader"
            with urllib.request.urlopen(url, timeout=5) as resp:
                data = json.loads(resp.read())
            return data["ControlNetLoader"]["input"]["required"]["control_net_name"][0]
        except Exception:
            return []

    # ------------------------------------------------------------------
    # Image upload
    # ------------------------------------------------------------------

    def upload_image(self, filepath, name=None):
        """Upload a local image to ComfyUI's input folder.
        Returns the filename ComfyUI assigned to it."""
        if name is None:
            name = os.path.basename(filepath)

        boundary = "----comfy-" + uuid.uuid4().hex
        with open(filepath, "rb") as f:
            file_data = f.read()

        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="{name}"\r\n'
            f"Content-Type: image/png\r\n\r\n"
        ).encode("utf-8") + file_data + f"\r\n--{boundary}--\r\n".encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/upload/image",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read())
        return result.get("name", name)

    # ------------------------------------------------------------------
    # Prompt / queue
    # ------------------------------------------------------------------

    def queue_prompt(self, workflow: dict) -> str:
        """Submit a workflow (API-format dict) and return the prompt_id."""
        payload = json.dumps({
            "prompt": workflow,
            "client_id": self.client_id,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/prompt",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
        if "error" in data:
            raise RuntimeError(f"ComfyUI queue error: {data['error']}\n{data.get('node_errors','')}")
        return data["prompt_id"]

    # ------------------------------------------------------------------
    # Result polling
    # ------------------------------------------------------------------

    def get_history(self, prompt_id: str) -> dict:
        url = f"{self.base_url}/history/{prompt_id}"
        with urllib.request.urlopen(url, timeout=10) as resp:
            return json.loads(resp.read())

    def wait_for_result(self, prompt_id: str, timeout=300, poll_interval=1.5,
                        progress_callback=None):
        """Block until ComfyUI finishes, return list of image info dicts."""
        deadline = time.time() + timeout
        dots = 0
        while time.time() < deadline:
            try:
                history = self.get_history(prompt_id)
                if prompt_id in history:
                    entry = history[prompt_id]
                    # check for execution error
                    if entry.get("status", {}).get("status_str") == "error":
                        msgs = entry.get("status", {}).get("messages", [])
                        raise RuntimeError(f"ComfyUI execution error: {msgs}")
                    outputs = entry.get("outputs", {})
                    for node_output in outputs.values():
                        if "images" in node_output:
                            return node_output["images"]
            except RuntimeError:
                raise
            except Exception:
                pass

            dots = (dots + 1) % 4
            if progress_callback:
                progress_callback("Generiere" + "." * (dots + 1))
            time.sleep(poll_interval)

        raise TimeoutError(f"ComfyUI generation timed out after {timeout}s")

    # ------------------------------------------------------------------
    # Image download
    # ------------------------------------------------------------------

    def download_image(self, filename: str, subfolder: str = "",
                       img_type: str = "output") -> bytes:
        params = urllib.parse.urlencode({
            "filename": filename,
            "subfolder": subfolder,
            "type": img_type,
        })
        url = f"{self.base_url}/view?{params}"
        with urllib.request.urlopen(url, timeout=30) as resp:
            return resp.read()

    # ------------------------------------------------------------------
    # High-level: full generation pipeline
    # ------------------------------------------------------------------

    def generate_character(
        self,
        workflow_path: str,
        positive_prompt: str,
        negative_prompt: str,
        model_name: str,
        sketch_path=None,
        seed=None,
        steps=28,
        cfg=6.5,
        sampler="dpmpp_2m",
        scheduler="karras",
        denoise=1.0,
        width=512,
        height=768,
        controlnet_name=None,
        controlnet_strength=0.9,
        progress_callback=None,
    ) -> str:
        """
        Full pipeline: upload sketch → patch workflow → queue → wait → download.
        Returns local path of the saved result PNG.
        """
        def _progress(msg):
            if progress_callback:
                progress_callback(msg)

        # Load workflow template
        with open(workflow_path, "r", encoding="utf-8") as f:
            workflow = json.load(f)

        # Upload sketch if provided and ControlNet is requested
        sketch_name = None
        if sketch_path and os.path.exists(sketch_path) and controlnet_name:
            _progress("Sketch wird hochgeladen...")
            sketch_name = self.upload_image(sketch_path)

        # Resolve seed
        if seed is None:
            seed = int(time.time() * 1000) % (2 ** 31)

        # Patch workflow parameters
        workflow = _patch_workflow(
            workflow,
            positive=positive_prompt,
            negative=negative_prompt,
            model=model_name,
            sketch_name=sketch_name,
            seed=seed,
            steps=steps,
            cfg=cfg,
            sampler=sampler,
            scheduler=scheduler,
            denoise=denoise,
            width=width,
            height=height,
            controlnet_name=controlnet_name,
            controlnet_strength=controlnet_strength,
        )

        _progress("Workflow wird gesendet...")
        prompt_id = self.queue_prompt(workflow)

        images = self.wait_for_result(
            prompt_id, timeout=300, progress_callback=progress_callback
        )

        if not images:
            raise RuntimeError("ComfyUI lieferte keine Ausgabebilder.")

        _progress("Bild wird heruntergeladen...")
        img_info = images[0]
        img_data = self.download_image(
            img_info["filename"],
            img_info.get("subfolder", ""),
            img_info.get("type", "output"),
        )

        out_path = os.path.join(
            tempfile.gettempdir(),
            f"ai_character_{int(time.time())}.png",
        )
        with open(out_path, "wb") as f:
            f.write(img_data)

        return out_path


# ------------------------------------------------------------------
# Workflow patching helper (module-level so it stays readable)
# ------------------------------------------------------------------

def _patch_workflow(workflow: dict, **kw) -> dict:
    """Replace placeholder values in a ComfyUI API-format workflow dict."""
    import copy
    wf = copy.deepcopy(workflow)

    # Find which text-encode nodes are positive vs. negative
    # Strategy: node with the higher text index (or explicit marker) is positive
    text_nodes = {}
    for nid, node in wf.items():
        if node.get("class_type") == "CLIPTextEncode":
            text_nodes[nid] = node["inputs"].get("text", "")

    # Heuristic: node IDs "2" positive, "3" negative — or detect by content
    pos_id = None
    neg_id = None
    for nid, txt in text_nodes.items():
        low = txt.lower()
        if any(w in low for w in ["low quality", "blurry", "bad anatomy", "deformed",
                                   "negative", "worst quality"]):
            neg_id = nid
        else:
            pos_id = nid

    for nid, node in wf.items():
        ct = node.get("class_type", "")
        inp = node.get("inputs", {})

        if ct == "CheckpointLoaderSimple":
            inp["ckpt_name"] = kw["model"]

        elif ct == "CLIPTextEncode":
            if nid == pos_id:
                inp["text"] = kw["positive"]
            elif nid == neg_id:
                inp["text"] = kw["negative"]

        elif ct == "LoadImage":
            if kw.get("sketch_name"):
                inp["image"] = kw["sketch_name"]

        elif ct == "KSampler":
            inp.update({
                "seed": kw["seed"],
                "steps": kw["steps"],
                "cfg": kw["cfg"],
                "sampler_name": kw["sampler"],
                "scheduler": kw["scheduler"],
                "denoise": kw["denoise"],
            })

        elif ct == "EmptyLatentImage":
            inp["width"] = kw["width"]
            inp["height"] = kw["height"]

        elif ct == "ControlNetLoader":
            if kw.get("controlnet_name"):
                inp["control_net_name"] = kw["controlnet_name"]

        elif ct in ("ControlNetApply", "ControlNetApplyAdvanced"):
            inp["strength"] = kw.get("controlnet_strength", 0.9)

    return wf
