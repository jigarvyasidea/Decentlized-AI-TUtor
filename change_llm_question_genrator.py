import json
import os
import re
from typing import List, Dict, Any
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from vector_store import VectorStorePGVector
from prompts import QUESTION_GENERATION_PROMPT

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


class LLMQuestionGenerator:
    def __init__(self, collection_name: str = "book_embeddings"):
        self.vector_store = VectorStorePGVector(collection_name)
        self.llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)

    def generate_questions_for_book(
        self, book_id: str, user_id: str, total_questions: int = None
    ) -> List[Dict[str, Any]]:
        questions_answers = []

        # Retrieve all chapters
        retrieved_chapters = self.vector_store.retrieve_relevant_chapter_chunks(book_id, "", k=50)
        chapter_names = list(dict.fromkeys(chunk["chapter_name"] for chunk in retrieved_chapters))

        if not chapter_names:
            print("[INFO] No chapters found.")
            return []

        num_chapters = len(chapter_names)

        # Determine questions per chapter
        if total_questions is not None:
            questions_per_chapter = max(1, total_questions // num_chapters)
        else:
            questions_per_chapter = 6  # default
            total_questions = min(questions_per_chapter * num_chapters, 40)

        for chapter_number, chapter_name in enumerate(chapter_names, start=1):
            chapter_chunks = self.vector_store.retrieve_relevant_chapter_chunks(book_id, chapter_name, k=10)
            combined_text = " ".join(chunk["text"] for chunk in chapter_chunks)[:6000]

            # Updated prompt with question_count
            prompt = QUESTION_GENERATION_PROMPT.format(
                text=combined_text,
                chapter_name=chapter_name,
                question_count=questions_per_chapter
            )

            try:
                response = self.llm.invoke(prompt)
                response_text = response.content if hasattr(response, "content") else str(response)

                if not response_text.strip():
                    print(f"[WARNING] Empty response for chapter: {chapter_name}")
                    continue

                json_data = self._extract_json_from_response(response_text)

                if "chapter_name" not in json_data or "questions_answers" not in json_data:
                    raise KeyError("Missing keys in LLM response JSON.")

                formatted_qa = {
                    "user_id": user_id,
                    "book_id": book_id,
                    "chapter_name": json_data["chapter_name"],
                    "chapter_number": chapter_number,
                    "questions_answers": json_data["questions_answers"]
                }

                questions_answers.append(formatted_qa)

            except Exception as e:
                print(f"[ERROR] Chapter: {chapter_name} — {e}")
                continue

        return questions_answers

    def _extract_json_from_response(self, response_text: str) -> Dict[str, Any]:
        try:
            json_start = response_text.find("{")
            json_end = response_text.rfind("}")
            if json_start == -1 or json_end == -1:
                raise ValueError("No JSON block found.")
            json_str = response_text[json_start : json_end + 1]
            return json.loads(json_str)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", response_text, re.DOTALL)
            if match:
                return json.loads(match.group())
            raise ValueError("Failed to extract valid JSON.")
