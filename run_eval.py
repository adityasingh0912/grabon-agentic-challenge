import asyncio
import json
import csv
import time
from pathlib import Path

# Load environment variables first
from dotenv import load_dotenv
load_dotenv()

from agent.loop import run
from agent.state import BudgetState, DocumentState, DocumentType
from agent.router import ModelRouter

async def main():
    # Define paths
    base_dir = Path(__file__).parent
    fixtures_path = base_dir / "eval" / "fixtures" / "documents.json"
    output_csv = base_dir / "eval_report.csv"

    # 1. Load the 12 fixtures
    with open(fixtures_path, "r", encoding="utf-8") as f:
        fixtures = json.load(f).get("fixtures", [])

    print(f"Loaded {len(fixtures)} fixtures. Starting eval run...")

    # 2. Initialize the Multi-Model Router
    router = ModelRouter()
    if not router.available_providers():
        print("ERROR: No API keys found. Please check your .env file.")
        return

    # 3. Open the CSV file and write the header
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Merchant ID", "Decision", "Confidence", "Steps", 
            "Tokens", "Cost (USD)", "Latency (s)"
        ])

        total_cost = 0.0
        total_tokens = 0
        total_latency = 0.0

        # 4. Loop through each document and run the agent
        for fixture in fixtures:
            merchant_id = fixture["id"]
            raw_text = fixture["raw_text"]
            doc_type_str = fixture.get("doc_type", "UNKNOWN")
            
            try:
                doc_type = DocumentType(doc_type_str)
            except ValueError:
                doc_type = DocumentType.UNKNOWN

            print(f"Processing {merchant_id}...")

            # Set up the budget and initial state
            state = DocumentState(
                merchant_id=merchant_id,
                raw_text=raw_text,
                doc_type_hint=doc_type,
                budget=BudgetState(
                    max_steps=10,
                    max_tool_calls=30,
                    max_tokens=40_000,
                    max_wall_seconds=180.0,
                    max_cost_usd=0.10,
                )
            )

            start_time = time.time()
            
            try:
                # Await the agent ReAct loop
                final_state = await run(state, router)
                latency = round(time.time() - start_time, 2)
                
                # Extract metrics
                decision = final_state.decision.value
                confidence = round(final_state.confidence_score, 2)
                steps = final_state.budget.steps_used
                tokens = final_state.budget.tokens_used
                cost = round(final_state.budget.cost_usd_used, 5)

                # Aggregate totals
                total_cost += cost
                total_tokens += tokens
                total_latency += latency

                # Write row to CSV
                writer.writerow([merchant_id, decision, confidence, steps, tokens, cost, latency])
                print(f"  -> {decision} | Conf: {confidence*100:.0f}% | Cost: ${cost} | Lat: {latency}s")

            except Exception as e:
                # Catch any unexpected crashes so the whole eval doesn't stop
                latency = round(time.time() - start_time, 2)
                print(f"  -> ERROR: {str(e)}")
                writer.writerow([merchant_id, "ERROR", 0.0, state.budget.steps_used, state.budget.tokens_used, round(state.budget.cost_usd_used, 5), latency])

        # Write summary row
        writer.writerow([])
        writer.writerow(["TOTALS", "", "", "", total_tokens, round(total_cost, 5), round(total_latency, 2)])

    print(f"\n✅ Eval run complete! Raw report saved to: {output_csv.absolute()}")

if __name__ == "__main__":
    # Run the async main loop
    asyncio.run(main())