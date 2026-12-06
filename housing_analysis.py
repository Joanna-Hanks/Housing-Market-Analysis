import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "housing_data.csv"
GRAPH_FOLDER = BASE_DIR / "graphs"


def load_data():
    # Read the housing dataset.
    data = pd.read_csv(DATA_FILE)

    # Find columns containing historical dates.
    dates = [col for col in data.columns if col[:4].isdigit()]

    # Keep the region names and housing values.
    data = data[["RegionName"] + dates]
    data = data.rename(columns={"RegionName": "State"})

    # Remove national totals from the state-level data.
    data = data[~data["State"].isin(["United States", "US"])]

    # Convert monthly columns into individual rows.
    data = data.melt(
        id_vars="State",
        var_name="Date",
        value_name="HomeValue"
    )

    # Convert dates and housing values to the correct data types.
    data["Date"] = pd.to_datetime(data["Date"])
    data["HomeValue"] = pd.to_numeric(data["HomeValue"], errors="coerce")

    # Remove missing, invalid, and duplicate records.
    data = data.dropna()
    data = data[data["HomeValue"] > 0]
    data = data.drop_duplicates(subset=["State", "Date"])
    data["Year"] = data["Date"].dt.year

    return data.sort_values("Date")


def show_summary(data):
    # Display basic information about the dataset.
    print("\n--- Dataset Summary ---")
    print(f"Total records: {len(data):,}")
    print(f"Total regions: {data['State'].nunique()}")
    print(f"First year: {data['Year'].min()}")
    print(f"Last year: {data['Year'].max()}")
    print(f"Average home value: ${data['HomeValue'].mean():,.2f}")
    print(f"Highest home value: ${data['HomeValue'].max():,.2f}")
    print(f"Lowest home value: ${data['HomeValue'].min():,.2f}")


def housing_trends(data):
    # Question 1: How have housing values changed over time?
    yearly = data.groupby("Year")["HomeValue"].mean()

    print("\n--- Housing Value Trends ---")
    for year, value in yearly.items():
        print(f"{year}: ${value:,.2f}")

    # Calculate the dollar and percentage changes.
    first = yearly.iloc[0]
    last = yearly.iloc[-1]
    change = last - first
    percent = (change / first) * 100

    print(f"\nStarting average: ${first:,.2f}")
    print(f"Ending average: ${last:,.2f}")
    print(f"Total change: ${change:,.2f}")
    print(f"Percentage change: {percent:.2f}%")

    if change > 0:
        print("Housing values increased over time.")
    elif change < 0:
        print("Housing values decreased over time.")
    else:
        print("Housing values remained unchanged.")


def regional_comparison(data, highest):
    # Question 2: Which states have the highest and lowest averages?
    averages = data.groupby("State")["HomeValue"].mean()

    # Sort the results and select the top five.
    if highest:
        results = averages.nlargest(5)
        print("\n--- Highest-Priced States ---")
    else:
        results = averages.nsmallest(5)
        print("\n--- Lowest-Priced States ---")

    for state, value in results.items():
        print(f"{state}: ${value:,.2f}")


def search_state(data):
    # Filter the dataset by the state entered by the user.
    name = input("Enter a state name: ").strip()
    state = data[data["State"].str.lower() == name.lower()]

    if state.empty:
        print("State not found.")
        return

    print(f"\n--- {state['State'].iloc[0]} Housing Analysis ---")
    print(f"Average value: ${state['HomeValue'].mean():,.2f}")
    print(f"Highest value: ${state['HomeValue'].max():,.2f}")
    print(f"Lowest value: ${state['HomeValue'].min():,.2f}")
    print(f"Latest value: ${state['HomeValue'].iloc[-1]:,.2f}")


def trend_graph(data):
    # Create a line graph showing annual housing trends.
    yearly = data.groupby("Year")["HomeValue"].mean()

    plt.figure(figsize=(10, 5))
    plt.plot(yearly.index, yearly.values, marker="o")
    plt.title("Average Housing Values Over Time")
    plt.xlabel("Year")
    plt.ylabel("Average Home Value ($)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(GRAPH_FOLDER / "housing_trends.png")
    plt.show()
    plt.close()


def regional_graph(data):
    # Compare the five highest and lowest priced states.
    averages = data.groupby("State")["HomeValue"].mean()
    highest = averages.nlargest(5)
    lowest = averages.nsmallest(5)
    comparison = pd.concat([highest, lowest]).sort_values()

    plt.figure(figsize=(10, 6))
    comparison.plot(kind="barh", color="steelblue")
    plt.title("Highest and Lowest Average Housing Values")
    plt.xlabel("Average Home Value ($)")
    plt.ylabel("State")
    plt.tight_layout()
    plt.savefig(GRAPH_FOLDER / "regional_comparison.png")
    plt.show()
    plt.close()


def main():
    # Load the dataset and create the graph folder.
    try:
        data = load_data()
    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"Unable to load housing data: {error}")
        return

    if data.empty:
        print("No valid housing records found.")
        return

    GRAPH_FOLDER.mkdir(exist_ok=True)

    # Continue displaying the menu until the user exits.
    while True:
        print("\n===== Housing Market Analysis =====")
        print("1. View Dataset Summary")
        print("2. Analyze Housing Trends")
        print("3. Highest-Priced States")
        print("4. Lowest-Priced States")
        print("5. Search for a State")
        print("6. Generate Housing Trend Graph")
        print("7. Generate Regional Comparison Graph")
        print("8. Exit")

        choice = input("\nEnter your choice: ")

        if choice == "1":
            show_summary(data)
        elif choice == "2":
            housing_trends(data)
        elif choice == "3":
            regional_comparison(data, True)
        elif choice == "4":
            regional_comparison(data, False)
        elif choice == "5":
            search_state(data)
        elif choice == "6":
            trend_graph(data)
        elif choice == "7":
            regional_graph(data)
        elif choice == "8":
            print("Thank you for using Housing Market Analysis!")
            break
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
