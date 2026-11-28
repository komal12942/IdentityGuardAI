
from app.database.connection import SessionLocal
from app.database.models import User, Document
from app.database.init_db import init_db
from app.database.crud import (
    create_document,
    create_screening,
    get_screening_history,
    update_screening,
    save_ocr_result,
    save_face_verification,
    save_risk_assessment,
    get_screening_results,
    delete_screening
)


init_db()

db = SessionLocal()

document_id = None
screening_id = None
user_id = None

try:
    # TEST 1: Retrieve existing user

    user = db.query(User).first()

    if user is None:
        raise RuntimeError(
            "No registered users found. Register an account first."
        )

    user_id = user.id

    print("PASS: Existing user retrieved")


    # TEST 2: Create document

    document = create_document(
        db=db,
        user_id=user_id,
        file_name="database_test.jpg",
        file_type="image/jpeg",
        file_size=1024,
        document_type="Test Document"
    )

    document_id = document.id

    print("PASS: Document metadata saved")


    # TEST 3: Create screening

    screening = create_screening(
        db=db,
        user_id=user_id,
        screening_type="Database Test",
        document_id=document_id
    )

    screening_id = screening.id

    print("PASS: Screening record created")


    # TEST 4: Save sample OCR result

    save_ocr_result(
        db=db,
        screening_id=screening_id,
        user_id=user_id,
        extracted_text="Sample test text",
        extracted_fields={
            "name": "Synthetic Test User",
            "document_number": "TEST001"
        },
        confidence_score=95.0
    )

    print("PASS: OCR result saved")


    # TEST 5: Save sample face verification

    save_face_verification(
        db=db,
        screening_id=screening_id,
        user_id=user_id,
        similarity_score=92.0,
        is_match=True,
        liveness_detected=None,
        remarks="Synthetic database test"
    )

    print("PASS: Face verification result saved")


    # TEST 6: Save sample risk assessment

    save_risk_assessment(
        db=db,
        screening_id=screening_id,
        user_id=user_id,
        risk_score=15.0,
        risk_level="Low",
        document_authenticity=90.0,
        tampering_detected=False,
        fraud_indicators=[],
        findings="Synthetic test result",
        recommendation="Testing only"
    )

    print("PASS: Risk assessment saved")


    # TEST 7: Update screening

    updated = update_screening(
        db=db,
        screening_id=screening_id,
        user_id=user_id,
        status="Completed",
        result="Test Result",
        risk_score=15.0,
        remarks="Database test completed"
    )

    assert updated.status == "Completed"

    print("PASS: Screening record updated")


    # TEST 8: Retrieve screening history

    history = get_screening_history(
        db=db,
        user_id=user_id
    )

    assert any(
        record.id == screening_id
        for record in history
    )

    print("PASS: Screening history retrieved")


    # TEST 9: Retrieve complete results

    results = get_screening_results(
        db=db,
        screening_id=screening_id,
        user_id=user_id
    )

    assert results is not None
    assert len(results["ocr_results"]) == 1
    assert len(results["face_verifications"]) == 1
    assert len(results["risk_assessments"]) == 1

    print("PASS: Complete screening results retrieved")


    # TEST 10: Verify ownership protection

    unauthorized = get_screening_results(
        db=db,
        screening_id=screening_id,
        user_id=-1
    )

    assert unauthorized is None

    print("PASS: Unauthorized access blocked")


    # TEST 11: Delete test screening

    deleted = delete_screening(
        db=db,
        screening_id=screening_id,
        user_id=user_id
    )

    assert deleted is True

    print("PASS: Screening record deleted")


    print("\nALL DATABASE TESTS PASSED")


except Exception as error:
    db.rollback()
    print("\nTEST FAILED:", error)
    raise


finally:
    db.rollback()

    try:
        if screening_id is not None:
            delete_screening(
                db,
                screening_id,
                user_id
            )

        if document_id is not None:
            document = db.get(Document, document_id)

            if document is not None:
                db.delete(document)
                db.commit()

        print("Test data cleaned up successfully.")

    finally:
        db.close()
