from pydantic import BaseModel, EmailStr, Field
from uuid import UUID


class DoctorRecord(BaseModel):
    first_name: str
    last_name: str
    clinic_name: str
    location: str
    speciality: str
    address: str
    phone: str
    email: EmailStr
    postal_code: str
    county: str
    years_experience: int = Field(ge=0)
    education: str
    languages: list[str]
    availability: str
    rating: float = Field(ge=0, le=5)


class SourceDoctorRecord(DoctorRecord):
    record_id: UUID
