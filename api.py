from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from embeddings import EmbeddingGenerator
from llm_question_generator import LLMQuestionGenerator
from store_questions_answers import StoreQuestionsAnswers
from vector_store import VectorStorePGVector
import tempfile
import os
import boto3
from io import BytesIO

os.environ["TOKENIZERS_PARALLELISM"] = "false"

app = FastAPI()

# Initialize AWS S3 client
s3 = boto3.client("s3")

# Initialize components
embedding_generator = EmbeddingGenerator()
question_generator = LLMQuestionGenerator()
store_qa = StoreQuestionsAnswers()
vector_store = VectorStorePGVector()

def format_api_response(user_id, book_id, questions_answers, row_id, created_on):
    formatted_questions = []

    for chapter in questions_answers:
        chapter_name = chapter["chapter_name"]
        chapter_number = chapter.get("chapter_number", None) 

        for qa in chapter["questions_answers"]:
            question_data = {
                "question": qa["question"],
                "question_type": determine_question_type(qa),
                "chapter_name": chapter_name,
                "chapter_number": chapter_number,
                "question_id": qa["question_id"]
            }

            if qa.get("options"):
                question_data["options"] = {
                    "option1": qa["options"][0],
                    "option2": qa["options"][1],
                    "option3": qa["options"][2],
                    "option4": qa["options"][3]
                }

            formatted_questions.append(question_data)
            
            if len(formatted_questions) >= 40:
                break
        if len(formatted_questions) >= 40:
            break

    return {
        "user_id": user_id,
        "book_id": book_id,
        "created_on": created_on,
        "status": "success",
        "row_id": row_id,
        "list": formatted_questions[:40]  # Ensuring max 40 questions
    }

def determine_question_type(qa):
    if "options" in qa:
        return "MCQ"
    elif "answer" in qa and isinstance(qa["answer"], bool):
        return "True/False"
    elif "question" in qa and "___" in qa["question"]:
        return "Fill_in_the_blanks"
    else:
        return "Text"

def download_from_s3(s3_url):
    """
    Downloads a file from S3 given its S3 URL.

    Args:
        s3_url (str): The full S3 URL (e.g., "s3://bucket-name/file.pdf")

    Returns:
        BytesIO: File content in memory.
    """
    if not s3_url.startswith("s3://"):
        raise HTTPException(status_code=400, detail="Invalid S3 URL format")

    s3_parts = s3_url.replace("s3://", "").split("/", 1)
    if len(s3_parts) < 2:
        raise HTTPException(status_code=400, detail="Invalid S3 URL format")

    bucket_name, file_key = s3_parts
    file_obj = s3.get_object(Bucket=bucket_name, Key=file_key)
    
    return BytesIO(file_obj["Body"].read())

@app.post("/generate-questions")
async def generate_questions(
    book_id: str = Form(...),
    user_id: str = Form(...),
    file: UploadFile = File(...),
    total_questions: int = Form(None)  # yha mene ek api me paramenr add kar diya h toal_question
):

    """
    Handles PDF upload via file or S3 URL, extracts text, generates embeddings, and stores questions & answers.

    Args:
        file (UploadFile): PDF file uploaded by the user (optional).
        s3_url (str): S3 URL for the file (optional).
        user_id (str): ID of the user.
        book_id (str): Unique identifier for the book.

    Returns:
        dict: Formatted API response.
    """
    # Ensure either a file is uploaded or an S3 URL is provided, but not both
    if not file and not s3_url:
        return {"status": "error", "message": "Either an uploaded file or an S3 URL is required"}
    if file and s3_url:
        return {"status": "error", "message": "Provide either an uploaded file or an S3 URL, not both"}

    # Handle file from S3
    if s3_url:
        file_content = download_from_s3(s3_url).read()
    else:
        # Read uploaded file content
        file_content = await file.read()

    # Use a temporary file to process the PDF
    with tempfile.NamedTemporaryFile(delete=True, suffix=".pdf") as temp_file:
        temp_file.write(file_content)
        temp_file.flush()
        temp_file_path = temp_file.name

        # Check if embeddings exist
        if vector_store.check_if_record_exist(book_id):
            questions_answers = question_generator.generate_questions_for_book(book_id, user_id)
            store_qa.store_questions_answers(user_id, book_id, questions_answers)
        else:
            # Generate embeddings
            embedding_generator.create_embeddings(temp_file_path, book_id)

            # Generate questions
            questions_answers = question_generator.generate_questions_for_book(book_id, user_id)

            # Store questions & answers
            store_qa.store_questions_answers(user_id, book_id, questions_answers)

        # Fetch stored data including row_id and time
        stored_data = store_qa.fetch_questions_answers(user_id, book_id)
        
        if not stored_data or "chapters" not in stored_data:
            return {"status": "error", "message": "No questions found"}

        created_on = stored_data["created_on"]
        row_id = stored_data["row_id"]
        chapters = stored_data["chapters"]

        return format_api_response(user_id, book_id, chapters, row_id, created_on) 


