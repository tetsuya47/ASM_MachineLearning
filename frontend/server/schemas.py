"""Public account contracts. Credential-bearing schemas never echo inputs."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoginInput(StrictModel):
    identifier: str = Field(min_length=1, max_length=254)
    password: str = Field(min_length=1, max_length=128, repr=False)


class RegisterInput(StrictModel):
    email: str = Field(min_length=3, max_length=254)
    display_name: str = Field(min_length=2, max_length=60)
    password: str = Field(min_length=12, max_length=128, repr=False)


class ProfileInput(StrictModel):
    display_name: str = Field(min_length=2, max_length=60)


class PasswordInput(StrictModel):
    current_password: str = Field(min_length=1, max_length=128, repr=False)
    new_password: str = Field(min_length=12, max_length=128, repr=False)


class WatchlistInput(StrictModel):
    tickers: list[str] = Field(max_length=10)


class StatusInput(StrictModel):
    status: Literal["active", "locked"]


class EmailInput(StrictModel):
    email: str = Field(min_length=3, max_length=254)


class User(StrictModel):
    id: str
    username: str
    email: str
    display_name: str
    role: Literal["admin", "user"]
    status: Literal["active", "locked"]
    created_at: str


class UserResponse(StrictModel):
    user: User


class Message(StrictModel):
    message: str


class WatchlistResponse(StrictModel):
    tickers: list[str]


class UsersResponse(StrictModel):
    items: list[User]
    total: int


class HistoryResponse(StrictModel):
    items: list[dict]
    total: int


class SummaryResponse(StrictModel):
    total_users: int
    active_users: int
    predictions: int
    measured_at: str
    prediction_success_rate: float | None
    total_customers: int
    sample_customers: int


class AuditItem(StrictModel):
    id: str
    actor: str
    action: str
    target_id: str | None
    occurred_at: str
    result: str


class AuditResponse(StrictModel):
    items: list[AuditItem]
    total: int


Experience = Literal["beginner", "intermediate", "experienced"]
Goal = Literal["learning", "long_term", "growth", "preservation"]
Risk = Literal["low", "medium", "high"]
Sector = Literal["Ngân hàng", "Bất động sản", "Thép", "Dầu khí"]


class CustomerFields(StrictModel):
    full_name: str = Field(min_length=2, max_length=80)
    city: str = Field(min_length=2, max_length=80)
    occupation: str = Field(min_length=2, max_length=100)
    experience_level: Experience
    investment_goal: Goal
    risk_tolerance: Risk
    interested_sectors: list[Sector] = Field(min_length=1, max_length=4)


class CustomerUpdate(CustomerFields):
    notes: str = Field(max_length=500)
    expected_version: int = Field(ge=1)


class CustomerSeed(CustomerFields):
    username: str
    customer_code: str
    notes: str = Field(max_length=500)
    initial_watchlist: list[str] = Field(min_length=1, max_length=10)


class CustomerProfile(CustomerFields):
    customer_code: str
    is_sample: bool
    source_version: str
    version: int
    created_at: str
    updated_at: str


class CustomerAdmin(CustomerProfile):
    user_id: str
    username: str
    email: str
    account_status: Literal["active", "locked"]
    notes: str
    watchlist: list[str]
    prediction_count: int
    active_sessions: int


class CustomersResponse(StrictModel):
    items: list[CustomerAdmin]
    total: int


class MyCustomerResponse(StrictModel):
    customer: CustomerProfile | None


class AdminPasswordInput(StrictModel):
    new_password: str = Field(min_length=12, max_length=128, repr=False)
