"""Private newline-delimited JSON protocol. Run in an isolated MLX environment."""

import contextlib
import json
import sys


def main():
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(sys.argv[1])
    sampler = make_sampler(temp=0.0)

    def infer(request):
        tokens = tokenizer.apply_chat_template(
            [dict(role="user", content=request["prompt"])],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if hasattr(tokens, "keys"):
            tokens = tokens["input_ids"]
        if len(tokens) > 4096:
            raise ValueError("context")
        options = request["options"]
        if not options:
            # Unconstrained A/B baselines for the offline experiment only.
            output, count = "", 0
            for chunk in stream_generate(model, tokenizer, prompt=tokens, sampler=sampler, max_tokens=80):
                output += chunk.text
                count = chunk.generation_tokens
        else:
            # Greedy constrained decoding. Prefill once, process forced spans in
            # a single forward pass, and score only valid branches of the trie.
            paths = [tokenizer.encode(s, add_special_tokens=False) for s in options]
            if max(map(len, paths)) > 512:
                raise ValueError("length")
            cache = make_prompt_cache(model)
            pending = list(tokens)
            prefix = []
            while len(paths) > 1:
                i = len(prefix)
                allowed = sorted({p[i] for p in paths})
                if len(allowed) == 1:
                    nxt = allowed[0]
                else:
                    logits = model(mx.array([pending]), cache=cache)[0, -1]
                    nxt = allowed[mx.argmax(logits[mx.array(allowed)]).item()]
                    pending = []
                pending.append(nxt)
                prefix.append(nxt)
                paths = [p for p in paths if p[i] == nxt]
            output = tokenizer.decode(paths[0])
            count = len(paths[0])
        return dict(text=output, input_tokens=len(tokens), output_tokens=count)

    def emit(**value):
        print(json.dumps(value, ensure_ascii=False), file=sys.__stdout__, flush=True)

    emit(ready=True)
    for line in sys.stdin:
        try:
            emit(**infer(json.loads(line)))
        except Exception:
            emit(error=True)


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        main()
