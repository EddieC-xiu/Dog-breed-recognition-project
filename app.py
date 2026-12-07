"""Gradio demo: upload a dog photo and see the top-3 breeds from both models.

Run:  python app.py   then open http://127.0.0.1:7860
For each method it loads the full-data run with the best validation accuracy.
"""
import glob, json
import gradio as gr
import torch

from common import DEVICE, plain_tf, load_splits
from models import MODELS


def best_run(method):
    runs = [json.load(open(f)) for f in glob.glob(f"results/{method}_aug*_frac1.0_seed*.json")]
    r = max(runs, key=lambda r: r["best_val_acc"])
    a = r["args"]
    return f"{method}_aug{int(a['augment'])}_frac1.0_seed{a['seed']}", r


def load_model(method):
    tag, r = best_run(method)
    model = MODELS[method](len(r["classes"]))
    model.load_state_dict(torch.load(f"checkpoints/{tag}.pt", map_location="cpu"))
    print(f"Method {method}: {tag} (val {r['best_val_acc']:.1%}, test {r['test_acc']:.1%})")
    return model.to(DEVICE).eval(), r


CLASSES = load_splits()["classes"]
PRETTY = [c.replace("_", " ") for c in CLASSES]
MODEL_A, RUN_A = load_model("A")
MODEL_B, RUN_B = load_model("B")


@torch.no_grad()
def predict(img):
    if img is None:
        return None, None
    x = plain_tf(img.convert("RGB")).unsqueeze(0).to(DEVICE)   # same preprocessing as the test set
    out = []
    for model in (MODEL_A, MODEL_B):
        p = torch.softmax(model(x), 1)[0].cpu().tolist()
        out.append(dict(zip(PRETTY, p)))
    return out


# one example image per breed from the test set
test = load_splits()["test"]
want = ["pug", "golden_retriever", "Siberian_husky", "Shih-Tzu", "Norfolk_terrier", "Eskimo_dog"]
EXAMPLES = [[next(p for p, y in test if CLASSES[y] == b)] for b in want]

with gr.Blocks(title="Dog Breed Recognition") as demo:
    gr.Markdown(
        "# Dog Breed Recognition\n"
        "Upload a dog photo. Two models trained on the same 10 Stanford Dogs breeds "
        "give their top-3 guesses.\n\n"
        f"Breeds: {', '.join(PRETTY)}"
    )
    with gr.Row():
        img = gr.Image(type="pil", label="Dog photo", height=360)
        with gr.Column():
            out_a = gr.Label(num_top_classes=3,
                             label=f"A: Transfer learning (MobileNetV2) — test acc {RUN_A['test_acc']:.0%}")
            out_b = gr.Label(num_top_classes=3,
                             label=f"B: CNN from scratch — test acc {RUN_B['test_acc']:.0%}")
    gr.Examples(EXAMPLES, inputs=img, label="Examples from the test set")
    gr.Markdown("Note: the models only know these 10 breeds. Any other dog (or a cat) "
                "will still be forced into one of them.")
    img.change(predict, inputs=img, outputs=[out_a, out_b])

if __name__ == "__main__":
    demo.launch()
