"""
[Prefect Master Flow] Full text pipeline (config-driven wrappers)

usage:
    python -m dataops.flows.text.text_pipeline_flow
"""
from __future__ import annotations
from prefect import flow


@flow(name="Full Text Pipeline (config-driven)")
def text_pipeline_flow():
    from dataops.flows.text.keyword_text_generation_flow import keyword_text_generation_flow
    from dataops.flows.text.contextual_text_generation_flow import contextual_text_generation_flow
    from dataops.flows.text.correction_text_generation_flow import correction_text_generation_flow
    from dataops.flows.text.text_verification_flow import text_verification_master_flow

    correction_text_generation_flow()
    keyword_text_generation_flow()
    contextual_text_generation_flow()
    text_verification_master_flow()


if __name__ == "__main__":
    text_pipeline_flow()


