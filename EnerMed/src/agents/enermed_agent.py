import json
from src.utils.llm import LLMRequest, LLMClient, parse_llm_vector


class EnerMedAgent:
    def __init__(
        self,
        llm_client: LLMClient,
        model: str,
        n_patterns,
        n_samples=3,
        temperature=0.3,
        max_tokens=None,
    ):
        self.llm = llm_client
        self.model = model
        self.n_patterns = n_patterns
        self.n_samples = n_samples
        self.temperature = temperature
        self.max_tokens = max_tokens

    def build_prompt(self, belief, candidates, history):
        system = "你是能源模型微调的模拟器，请根据处方预测各模式的性能变化（after MAE - baseline MAE，可正可负）。仅输出JSON数组，不要输出额外文本。"
        user = {
            "belief_matrix": belief.tolist(),
            "candidates": candidates,
            "history": history[-5:],
            "output_format": "仅输出JSON数组，如: [0.01, -0.02, 0.00, ...]，长度为M。数值表示 MAE 变化量(after-baseline)，可正可负。",
        }
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
        ]

    def predict_outcomes(self, belief, candidates, history):
        messages = self.build_prompt(belief, candidates, history)
        request = LLMRequest(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            extra={"n": self.n_samples},
        )
        response = self.llm.chat(request)
        outputs = []
        for choice in response.get("choices", []):
            text = choice.get("message", {}).get("content", "")
            try:
                outputs.append(parse_llm_vector(text, self.n_patterns))
            except Exception:
                continue
        if not outputs:
            raise ValueError("LLM 没有返回可解析的向量。")
        return outputs
