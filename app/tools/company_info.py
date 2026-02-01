from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

# Base
from app.tools.base import BaseTool


class QueryType(str, Enum):
    """Types of company information queries."""

    CEO = "ceo"
    VALUES = "values"
    HISTORY = "history"
    PRODUCTS = "products"
    HEADQUARTERS = "headquarters"
    FOUNDED = "founded"
    ALL = "all"


class CompanyInfoInput(BaseModel):
    query_type: QueryType = Field(
        description=(
            "Type of information to retrieve. Options: "
            "'ceo' (CEO details), 'values' (company values), "
            "'history' (company history), 'products' (main products), "
            "'headquarters' (office location), 'founded' (founding year), "
            "'all' (all available information)"
        )
    )
    company_name: str = Field(
        default="Progress Software",
        description="Company name to query (defaults to Progress Software)",
    )


class CompanyInfoTool(BaseTool[CompanyInfoInput]):
    """
    Tool for retrieving company information.

    Provides factual data about Progress Software or other companies including:
    - CEO and leadership information
    - Company values and culture
    - Product portfolio
    - Company history and founding
    - Headquarters location

    Returns verified information with source attribution.
    """

    name = "company_info"
    description = (
        "Retrieves factual information about Progress Software or other companies. "
        "Use this tool for questions about: CEO and leadership, company values, "
        "founding date and history, headquarters location, and products. "
        "Returns verified company information with source attribution."
    )
    input_model = CompanyInfoInput

    COMPANY_DATA: dict[str, dict[str, Any]] = {
        "Progress Software": {
            "ceo": {
                "name": "Yogesh Gupta",
                "title": "President and Chief Executive Officer",
                "start_date": "2016-10-01",
                "years_in_role": 9,
                "previous_role": "CEO of KANA Software",
            },
            "values": [
                "Customer Success - Dedicated to helping customers achieve results and outcomes",
                "Innovation - Continuously advancing technology and product capabilities",
                "Integrity - Conducts business with ethical and transparent standards",
                "Accountability - Takes ownership of commitments and outcomes",
                "Teamwork - Collaborates across teams to solve customer challenges",
            ],
            "founded": {
                "year": 1981,
                "founders": [
                    "Joseph W. Alsop",
                    "Clyde Kessel",
                    "Chip Ziering",
                    "Mary Székely",
                ],
                "original_name": "Data Language Corporation (DLC)",
                "context": "Founded in Massachusetts, originally focused on the Progress 4GL development environment for enterprise applications",
            },
            "headquarters": {
                "address": "15 Wayside Road",
                "city": "Burlington",
                "state": "Massachusetts",
                "country": "USA",
                "zip_code": "01803",
            },
            "products": [
                {
                    "name": "OpenEdge",
                    "description": "Comprehensive enterprise application development platform, including a database and business language",
                    "category": "Application Development",
                },
                {
                    "name": "Telerik",
                    "description": "Developer tools and UI components for .NET and JavaScript",
                    "category": "Developer Tools",
                },
                {
                    "name": "Kendo UI",
                    "description": "JavaScript UI component library for modern web and mobile applications",
                    "category": "Frontend Development",
                },
                {
                    "name": "Sitefinity",
                    "description": "Digital experience and content management platform",
                    "category": "Digital Experience",
                },
                {
                    "name": "Chef",
                    "description": "Infrastructure automation platform (configuration management and compliance)",
                    "category": "DevOps",
                },
                {
                    "name": "Kemp LoadMaster",
                    "description": "Application delivery and load balancing solution",
                    "category": "Infrastructure",
                },
                {
                    "name": "MOVEit",
                    "description": "Managed file transfer and secure automation platform",
                    "category": "Data Transfer & Security",
                },
                {
                    "name": "ShareFile",
                    "description": "Secure file sharing, collaboration, workflow automation, and eSignature solution",
                    "category": "Content Collaboration",
                },
                {
                    "name": "Agentic RAG",
                    "description": "AI-powered Retrieval-Augmented Generation platform for building intelligent apps",
                    "category": "Artificial Intelligence",
                },
            ],
            "history": {
                "founded_year": 1981,
                "ipo_year": 1991,
                "key_acquisitions": [
                    {"company": "Telerik", "year": 2014},
                    {"company": "Chef Software", "year": 2020},
                    {"company": "Kemp Technologies", "year": 2021},
                    {"company": "MarkLogic", "year": 2023},
                    {"company": "ShareFile", "year": 2024},
                    {"company": "Nuclia", "year": 2025},
                ],
                "notes": [
                    "Originally named Data Language Corporation before rebranding to Progress Software in 1987",
                    "Focus expanded from 4GL development environments to modern digital experience platforms, AI and data solutions",
                ],
                "employees": "~3,400 (approximate recent count)",
                "notable_milestones": [
                    "Company went public on NASDAQ under ticker PRGS in 1991",
                    "Rebranded publicly to 'Progress' around 2016 as part of strategic repositioning",
                ],
            },
        }
    }

    async def _execute(self, params: CompanyInfoInput) -> dict[str, Any]:
        company_data = self.COMPANY_DATA.get(params.company_name)

        if not company_data:
            return {
                "error": f"No information available for company: {params.company_name}",
                "available_companies": list(self.COMPANY_DATA.keys()),
                "suggestion": "Try querying 'Progress Software' for available data",
            }

        if params.query_type == QueryType.ALL:
            return {
                "company": params.company_name,
                "data": company_data,
            }

        query_key = params.query_type.value
        if query_key not in company_data:
            return {
                "error": f"Query type '{query_key}' not available for {params.company_name}",
                "available_queries": list(company_data.keys()),
            }

        return {
            "company": params.company_name,
            "query_type": query_key,
            "data": company_data[query_key],
        }

    def _get_source_description(
        self,
        params: CompanyInfoInput,
        result: dict[str, Any],
    ) -> str:
        if "error" in result:
            return f"{self.name} - query failed"

        return (
            f"Corporate Info Database - "
            f"{params.query_type.value} information for {params.company_name}"
        )
