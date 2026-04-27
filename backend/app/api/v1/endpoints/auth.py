from datetime import timedelta
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, EmailStr
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.security import (
    ACCESS_TOKEN_EXPIRE_MINUTES,
    create_access_token,
    get_current_user,
    get_password_hash,
    verify_password,
)
from app.db.session import get_db
from app.models.user import User, RoleEnum

router = APIRouter()

STATE_OPTIONS = [
    "Andhra Pradesh",
    "Arunachal Pradesh",
    "Assam",
    "Bihar",
    "Chhattisgarh",
    "Goa",
    "Gujarat",
    "Haryana",
    "Himachal Pradesh",
    "Jharkhand",
    "Karnataka",
    "Kerala",
    "Madhya Pradesh",
    "Maharashtra",
    "Manipur",
    "Meghalaya",
    "Mizoram",
    "Nagaland",
    "Odisha",
    "Punjab",
    "Rajasthan",
    "Sikkim",
    "Tamil Nadu",
    "Telangana",
    "Tripura",
    "Uttar Pradesh",
    "Uttarakhand",
    "West Bengal",
    "Andaman and Nicobar Islands",
    "Chandigarh",
    "Dadra and Nagar Haveli and Daman and Diu",
    "Delhi",
    "Jammu and Kashmir",
    "Ladakh",
    "Lakshadweep",
    "Puducherry",
]
ALLOWED_STATE_LOOKUP = {state.lower(): state for state in STATE_OPTIONS}


class UserCreate(BaseModel):
    email: EmailStr
    password: str
    full_name: str
    national_id_linked: str
    state: str


class AdminRegister(UserCreate):
    admin_secret: str
    role: RoleEnum = RoleEnum.SUPER_ADMIN
    state: Optional[str] = None


class AdminLogin(BaseModel):
    email: EmailStr
    password: str
    admin_secret: str


class UserOut(BaseModel):
    id: int
    email: str
    full_name: str
    role: str
    national_id_linked: str
    state: Optional[str] = None
    is_blocked: bool


class Token(BaseModel):
    access_token: str
    token_type: str
    user: UserOut


def serialize_user(user: User) -> UserOut:
    return UserOut(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role.value if hasattr(user.role, "value") else str(user.role),
        national_id_linked=user.national_id_linked,
        state=user.state,
        is_blocked=bool(user.is_blocked),
    )


async def ensure_unique_user_identity(db: AsyncSession, email: str, national_id_linked: str):
    stmt = select(User).where(
        or_(User.email == email, User.national_id_linked == national_id_linked)
    )
    result = await db.execute(stmt)
    existing_user = result.scalar_one_or_none()
    if not existing_user:
        return
    if existing_user.email == email:
        raise HTTPException(status_code=400, detail="Email already registered")
    raise HTTPException(status_code=400, detail="National ID already linked")


def enforce_admin_secret(admin_secret: str):
    if admin_secret != settings.ADMIN_SECRET:
        raise HTTPException(status_code=401, detail="Invalid admin secret")


def normalize_state(state_value: str) -> str:
    state_key = state_value.strip().lower()
    if state_key not in ALLOWED_STATE_LOOKUP:
        raise HTTPException(status_code=400, detail="Invalid state selection")
    return ALLOWED_STATE_LOOKUP[state_key]


@router.post("/register", response_model=Token)
async def register(user_in: UserCreate, db: AsyncSession = Depends(get_db)):
    await ensure_unique_user_identity(db, user_in.email, user_in.national_id_linked)
    user_state = normalize_state(user_in.state)

    new_user = User(
        email=user_in.email,
        hashed_password=get_password_hash(user_in.password),
        full_name=user_in.full_name,
        national_id_linked=user_in.national_id_linked,
        role=RoleEnum.USER,
        state=user_state,
    )
    db.add(new_user)
    await db.commit()
    await db.refresh(new_user)

    access_token = create_access_token(
        data={"sub": str(new_user.id)},
        expires_delta=timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
    )
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "user": serialize_user(new_user),
    }


@router.post("/login", response_model=Token)
async def login(form_data: OAuth2PasswordRequestForm = Depends(), db: AsyncSession = Depends(get_db)):
    stmt = select(User).where(User.email == form_data.username)
    result = await db.execute(stmt)
    user = result.scalar_one_or_none()

    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(status_code=400, detail="Incorrect email or password")
    if user.is_blocked:
        raise HTTPException(status_code=403, detail="User account is blocked")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="User account is inactive")

    access_token = create_access_token(
        data={"sub": str(user.id)},
        expires_delta=timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
    )
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "user": serialize_user(user),
    }


@router.post("/admin/register", response_model=Token)
async def register_admin(
    user_in: AdminRegister, db: AsyncSession = Depends(get_db)
):
    enforce_admin_secret(user_in.admin_secret)

    if user_in.role == RoleEnum.USER:
        raise HTTPException(status_code=400, detail="Admin registration cannot create USER role")
    if user_in.role == RoleEnum.REGIONAL_ADMIN and not user_in.state:
        raise HTTPException(
            status_code=400,
            detail="Regional admin registration requires a state value",
        )
    regional_state = normalize_state(user_in.state) if user_in.role == RoleEnum.REGIONAL_ADMIN else None

    await ensure_unique_user_identity(db, user_in.email, user_in.national_id_linked)

    new_admin = User(
        email=user_in.email,
        hashed_password=get_password_hash(user_in.password),
        full_name=user_in.full_name,
        national_id_linked=user_in.national_id_linked,
        role=user_in.role,
        state=regional_state,
        is_active=True,
        is_blocked=False,
    )
    db.add(new_admin)
    await db.commit()
    await db.refresh(new_admin)

    access_token = create_access_token(
        data={"sub": str(new_admin.id)},
        expires_delta=timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
    )
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "user": serialize_user(new_admin),
    }


@router.post("/admin/login", response_model=Token)
async def login_admin(payload: AdminLogin, db: AsyncSession = Depends(get_db)):
    enforce_admin_secret(payload.admin_secret)

    stmt = select(User).where(User.email == payload.email)
    result = await db.execute(stmt)
    user = result.scalar_one_or_none()

    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(status_code=400, detail="Incorrect email or password")
    if user.role not in (RoleEnum.SUPER_ADMIN, RoleEnum.REGIONAL_ADMIN):
        raise HTTPException(status_code=403, detail="User is not an admin")
    if user.is_blocked:
        raise HTTPException(status_code=403, detail="Admin account is blocked")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="Admin account is inactive")

    access_token = create_access_token(
        data={"sub": str(user.id)},
        expires_delta=timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
    )
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "user": serialize_user(user),
    }


@router.get("/me")
async def read_users_me(current_user: User = Depends(get_current_user)):
    return serialize_user(current_user)
