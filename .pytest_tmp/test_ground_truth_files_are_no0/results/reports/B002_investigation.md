# Pharmaceutical Supply Chain Investigation Report

## Batch Reference

Batch B002 is recorded as drug DRUG002 with quantity 200 and declared manufacturer M002. [E1]

## Summary

The batch received an integrity-risk score of 0.9500 and was flagged for investigation. [E2]
The inspection plan rank is 1 and selected_under_default_budget is True. [E3]

## Timeline

- Event E1 recorded manufactured at 2025-01-01 00:00:00 at node M002. [E5]
- Event E2 recorded received at 2025-01-02 00:00:00 at node D001. [E6]

## Findings

The evidence pack records 2 timeline events for this batch. [E4]
The evidence pack records 1 custody-rule violations for this batch. [E7]
- Custody rule missing_handover recorded severity medium at node D001. [E8]

## Probable Source

- Ranked source candidate 1 is distributor D001 with suspect score 0.8000; this ranking is an investigative lead rather than proof of misconduct. [E9]
- Ranked source candidate 2 is warehouse W002 with suspect score 0.7000; this ranking is an investigative lead rather than proof of misconduct. [E10]

## Recommended Action

Recommended action: inspect the physical batch and audit the associated custody records before release. [E2][E5]
Recommended action: review ranked source candidates as investigative leads that require verification, not as determinations of guilt. [E9]

## Consumer Summary

Batch B002 was flagged for investigation with integrity-risk score 0.9500. [E2]
The custody timeline contains 2 recorded events and 1 recorded custody-rule violations. [E4][E7]
The proposed next step is verification through inspection and custody-record audit before release. [E2][E3]
