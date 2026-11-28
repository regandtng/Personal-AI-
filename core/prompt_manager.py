from typing import List, Dict, Optional
from core.config import settings

class PromptManager:
    def __init__(self, base_system_prompt: str = settings.system_prompt):
        self.base_system_prompt = base_system_prompt

    def build_prompt_context(
        self,
        history: List[Dict[str, str]],
        new_user_message: str,
        memory_context: Optional[str] = None
    ) -> List[Dict[str, str]]:
        """
        Assemble the final list of messages sent to local LLM:
        1. System message (Base prompt + memory context if present)
        2. Previous conversation history
        3. Latest user query
        """
        full_system = settings.system_prompt
        if memory_context:
            full_system += (
                f"\n\n[KÝ ỨC DÀI HẠN VỀ NGƯỜI DÙNG & DỰ ÁN]:\n"
                f"{memory_context}\n"
                f"-> YÊU CẦU QUAN TRỌNG: Bạn BIẾT RÕ người dùng là ai dựa theo ký ức trên. Hãy khẳng định và xưng hô chuẩn xác danh tính của họ."
            )

        messages = [{"role": "system", "content": full_system}]

        for msg in history:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role in ("user", "assistant"):
                messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": new_user_message})
        return messages

prompt_manager = PromptManager()
