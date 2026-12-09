import asyncio

from backend.workflows.runner import run_research


async def main():

    topic = "Applications of artificial intelligence in healthcare"

    print("\n" + "=" * 80)
    print("RESEARCHX - VERIFICATION DIAGNOSTIC")
    print("=" * 80)

    try:

        result = await run_research(topic)

        print("\nWORKFLOW STATUS:")
        print(result.get("status"))

        print("\nSOURCE COUNT:")
        print(len(result.get("sources", [])))

        print("\nCLAIM COUNT:")
        print(len(result.get("claims", [])))

        print("\nVERIFICATION RESULTS:")
        print("-" * 80)

        for index, item in enumerate(
            result.get("verification_results", []),
            start=1,
        ):

            print(f"\nCLAIM {index}:")
            print("Claim:", item.get("claim"))
            print("Status:", item.get("status"))
            print("Evidence:", item.get("evidence"))
            print("Source URLs:", item.get("source_urls"))
            print("Explanation:", item.get("explanation"))

        print("\n" + "=" * 80)
        print("DIAGNOSTIC COMPLETED")
        print("=" * 80)

    except Exception as exc:

        print("\nDIAGNOSTIC FAILED:")
        print(repr(exc))

        raise


if __name__ == "__main__":
    asyncio.run(main())