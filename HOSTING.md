# 🏠 Hosting Guide — MedVoice Agent

A clear breakdown of every realistic hosting option, from completely free to 
production-grade, so you can choose what fits your needs.

---

## TL;DR Recommendation

| Situation | Best Option | Est. Cost |
|-----------|-------------|-----------|
| Just testing it yourself | `gradio share=True` on your own PC | **Free** (if you have a GPU) |
| No GPU at home, light personal use | HF Spaces ZeroGPU (PRO) | **$9/mo** |
| Sharing with a team or heavy use | RunPod on-demand GPU | **~$0.40–0.70/hr** |
| Absolute cheapest cloud GPU | Vast.ai marketplace | **~$0.15–0.35/hr** |
| Production / always-on | RunPod serverless or Lambda Labs | **varies** |

---

## Option 1 — Your Own Machine (Free)

If you have an NVIDIA GPU with ≥16 GB VRAM at home (e.g. RTX 3090, 4090, or any 
datacenter card), this is the easiest and completely free approach.

```bash
# Install dependencies
pip install -r requirements.txt

# Run with a public share link
python app.py
```

Gradio will print a public URL like `https://abc123.gradio.live` that works on 
your phone from anywhere in the world for 72 hours. Just re-run when it expires.

**Pros:** Free, full control, no upload limits  
**Cons:** Your PC must stay on; 72-hour link expiry; home internet speed matters  
**VRAM needed:** ~10 GB for MedGemma 1.5 4B in bfloat16; 16 GB is comfortable

---

## Option 2 — HuggingFace Spaces ZeroGPU

**Is it free?** Partially. ZeroGPU Spaces are free to *use as a visitor*, but to 
*host* a ZeroGPU Space (i.e. be the developer), you need HF PRO at **$9/month**.

**What you get with PRO:**
- Host up to 10 ZeroGPU Spaces
- Dynamically allocated NVIDIA H200 (70 GB VRAM!) — only charged when actually 
  computing, not when idle
- ~25 min/day of H200 GPU time (resets every 24 hours)
- 8× more quota than free users

**Is it suitable?** Yes, for personal/demo use. The H200 is powerful and the 
4B model loads quickly. The daily quota is the main limitation — it's enough for 
dozens of queries per day but not unlimited.

### Setup Steps

1. Create a free HF account → upgrade to PRO ($9/mo)
2. Create a new Space: `New Space → Gradio SDK → ZeroGPU hardware`
3. Push these 3 files to the Space repo:
   ```
   app.py
   requirements.txt
   README.md   ← the one with the YAML front-matter (already included)
   ```
4. HF builds and deploys automatically. Your Space URL works on any phone browser.

**Pros:** No server management, scales to zero (no idle cost), H200 is fast  
**Cons:** $9/mo PRO required to host; daily quota limits; cold start ~60–90s  
**Best for:** Personal use, demos, hackathons

---

## Option 3 — RunPod (Best Balance of Cost + Reliability)

RunPod is purpose-built for AI workloads. You rent a GPU by the hour, run your 
Gradio app, and access it via a public URL.

### Rough Pricing (current, changes frequently)
| GPU | Community Cloud | Good for |
|-----|----------------|----------|
| RTX 4090 (24 GB) | ~$0.44/hr | MedGemma 4B easily fits |
| A100 40GB | ~$0.60/hr | Comfortable headroom |
| RTX 3090 (24 GB) | ~$0.34/hr | Budget option |

A 2-hour session costs less than a coffee ☕.

### Setup Steps

1. Sign up at runpod.io, add $10 credit
2. Deploy a **GPU Pod** → choose PyTorch template
3. SSH in or use the web terminal:
   ```bash
   git clone <your-repo-or-upload-files>
   pip install -r requirements.txt
   python app.py --share
   ```
4. Gradio gives you a public link. Or expose port 7860 via RunPod's port 
   forwarding for a stable URL.

**Pros:** Reliable, AI-optimised, good templates, persistent storage available  
**Cons:** You pay while the pod is running (remember to stop it!)  
**Best for:** Regular personal use, sharing with colleagues

---

## Option 4 — Vast.ai (Cheapest Cloud Option)

Vast.ai is a GPU marketplace — individuals rent out spare GPU capacity. Prices 
are 40–70% lower than traditional clouds, but reliability varies by host.

**Example pricing:** RTX 3090 from ~$0.16/hr, A100 from ~$0.52/hr

**Best for:** Experiments, infrequent use, budget-sensitive projects  
**Watch out for:** Instances can occasionally be interrupted; less polished UX

Setup is similar to RunPod — you get a Linux container and SSH access.

---

## Option 5 — Google Colab (Free Tier, Limited)

If you just want to experiment without spending anything:

1. Open a Colab notebook with a T4 GPU (free tier)
2. Run the install and launch commands
3. Use `demo.launch(share=True)` to get a public URL

**Limitations:** T4 has 15 GB VRAM — MedGemma 4B fits but is tight. Sessions 
time out after ~12 hours of inactivity. Not reliable for ongoing use.

---

## Memory Requirements Summary

| Component | VRAM |
|-----------|------|
| MedASR (105M) | ~0.5 GB |
| MedGemma 1.5 4B (bfloat16) | ~9 GB |
| Kokoro TTS (82M) | ~0.5 GB |
| **Total** | **~10 GB** (16 GB recommended) |

Any GPU with 16 GB VRAM will run this comfortably. A 24 GB card (RTX 3090/4090) 
gives plenty of headroom.

---

## Using on Your Phone

Regardless of which hosting option you choose, the app works in any mobile 
browser — no app install needed. Just open the Gradio URL.

- **Microphone:** Tap the mic button in Gradio — mobile browsers support this
- **Camera:** Use the image upload widget → tap "camera" to take a photo directly
- **Tip:** Add the Gradio URL to your home screen (iOS: Share → Add to Home Screen) 
  for an app-like experience

---

## Quick Decision Guide

```
Do you have a GPU at home?
  ├─ YES → Use gradio share=True. It's completely free.
  └─ NO  →
       Do you want the simplest setup and don't mind $9/mo?
         ├─ YES → HuggingFace Spaces ZeroGPU (PRO)
         └─ NO  →
              Do you want cheapest possible cloud?
                ├─ YES → Vast.ai (~$0.16–0.35/hr, pay only when using)
                └─ NO (want reliability) → RunPod (~$0.34–0.60/hr)
```
