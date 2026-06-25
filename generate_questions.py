# --- CONFIGURAZIONE ---
API_KEY = "" #Put here your api key
CARTELLA_DOCUMENTI = "./markdown"  # Change with your path
FILE_OUTPUT = "dataset_qa.csv"
MODELLO = "deepseek-v4-pro"  # Change if you have a specific endpoint
DOMANDE_PER_SENTENZA = 3
MAX_CHIAMATE_AL_MINUTO = 100

import os
import glob
import csv
import time
from collections import deque
from typing import List, Literal
from openai import OpenAI
from pydantic import BaseModel, ValidationError, Field

# --- PYDANTIC MODELS ---
class Question(BaseModel):
    question: str
    answer: Literal["Yes", "No"]
    reference_citation: str = ""
    answer_type: Literal["Direct", "Synthesis"] = "Direct"


class ModelResponse(BaseModel):
    questions: List[Question] = Field(default_factory=list)


# Initialize the DeepSeek client
client = OpenAI(api_key=API_KEY, base_url="https://api.deepseek.com")

# Tracks the timestamps of the last API calls
_call_timestamps = deque()


def respect_rate_limit():
    """Blocks execution if necessary to avoid exceeding MAX_CHIAMATE_AL_MINUTO."""
    now = time.monotonic()
    while _call_timestamps and now - _call_timestamps[0] >= 60:
        _call_timestamps.popleft()

    if len(_call_timestamps) >= MAX_CHIAMATE_AL_MINUTO:
        wait = 60 - (now - _call_timestamps[0]) + 0.1
        if wait > 0:
            print(f"   [Rate limit] Reached {MAX_CHIAMATE_AL_MINUTO} calls/min. Waiting {wait:.1f}s...")
            time.sleep(wait)
        now = time.monotonic()
        while _call_timestamps and now - _call_timestamps[0] >= 60:
            _call_timestamps.popleft()

    _call_timestamps.append(time.monotonic())


def generate_questions(judgment_text, num_questions) -> List[Question]:
    """Calls the API to generate decontextualized Yes/No questions."""

    system_prompt = f"""
    You are an expert legal assistant. Your task is to read the provided document and generate EXACTLY {num_questions} questions that can be answered only with "Yes" or "No".

    Strict rules for generation:
    1. The questions must be based EXCLUSIVELY on the provided text.
    2. IMPORTANT (DECONTEXTUALIZATION): The question must be formulated in a self-contained way.
       Whoever reads it must be able to understand the query and answer WITHOUT knowing which specific judgment or news case it refers to.
       NEVER USE expressions such as "In this judgment...", "In the case at hand...", "The appellant in the case...", "The judge's decision...".
       Transform the specific case into a question about the applied legal principle (e.g. instead of "Did the appellant Smith meet the deadline?", use "Is the deadline to challenge a disciplinary dismissal 60 days?").
    3. For each question, specify in the "answer_type" field whether the solution is written precisely ("Direct") or whether it requires an ability to rework/synthesize the text ("Synthesis").

    Respond by PROVIDING EXCLUSIVELY a valid JSON object with the structure indicated below, with no text before or after.

    Required JSON format:
    {{
      "questions": [
        {{
          "question": "Does exceeding the speed limit always result in points being deducted from the license?",
          "answer": "Yes",
          "reference_citation": "Article 142 of the Highway Code provides that exceeding the speed by more than 10 km/h results in the loss of at least 3 points...",
          "answer_type": "Direct"
        }}
      ]
    }}
    The value of "answer_type" can only be: "Direct" or "Synthesis".
    """

    try:
        respect_rate_limit()
        response = client.chat.completions.create(
            model=MODELLO,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Judgment text:\n\n{judgment_text}"}
            ],
            response_format={"type": "json_object"},
            temperature=0.3
        )

        response_text = response.choices[0].message.content
        print(response_text)
        data = ModelResponse.model_validate_json(response_text)
        return data.questions

    except ValidationError as e:
        print(f"Pydantic validation error: {e}")
        return []
    except Exception as e:
        print(f"API or parsing error: {e}")
        return []


def main():
    files_to_process = glob.glob(os.path.join(CARTELLA_DOCUMENTI, "*.md"))
    total_files = len(files_to_process)

    if total_files == 0:
        print(f"No .md file found in the folder {CARTELLA_DOCUMENTI}")
        return

    print(f"Found {total_files} documents. Starting generation (target: {DOMANDE_PER_SENTENZA} questions per document)...")

    csv_columns = ["Source_File", "Question", "Answer", "Reference_Citation", "Answer_Type"]

    with open(FILE_OUTPUT, mode='w', newline='', encoding='utf-8-sig') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_columns, delimiter=';')
        writer.writeheader()

        total_question_count = 0

        for i, file_path in enumerate(files_to_process, 1):
            file_name = os.path.basename(file_path)
            print(f"[{i}/{total_files}] Processing: {file_name}")

            with open(file_path, 'r', encoding='utf-8') as f:
                judgment_text = f.read()

            question_list = generate_questions(judgment_text, DOMANDE_PER_SENTENZA)

            for q in question_list:
                writer.writerow({
                    "Source_File": file_name,
                    "Question": q.question.strip(),
                    "Answer": q.answer.strip(),
                    "Reference_Citation": q.reference_citation.strip(),
                    "Answer_Type": q.answer_type.strip()
                })
                total_question_count += 1

            print(f"   -> Added {len(question_list)} questions to the CSV.")

    print(f"\nProcedure completed successfully!")
    print(f"Generated file: {FILE_OUTPUT}")
    print(f"Total number of questions saved: {total_question_count}")


if __name__ == "__main__":
    main()