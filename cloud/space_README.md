---
title: UltimateKVCache
emoji: 🧪
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.9.1
python_version: "3.10"
app_file: app.py
pinned: false
---

Private GPU runner for the KV-cache evaluation (Qwen3-4B-Instruct-2507). The app only runs when GPU hardware is attached and
`RUN_PLAN` is set; it pauses itself when the plan is finished. Results are pushed to a private dataset repo.

