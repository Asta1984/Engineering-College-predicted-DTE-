import joblib
import pandas as pd
import gradio as gr
import seaborn as sns
import matplotlib.pyplot as plt

# ==========================================
# Load Model and Dataset
# ==========================================
loaded_model = joblib.load("college_predictor_2_1 .pkl")
df = pd.read_csv("df.csv")

# Remove duplicates
college_list = df.drop_duplicates()

# ==========================================
# Prediction Function
# ==========================================
def predict_colleges(
    student_rank,
    branch,
    allotted_category,
    institute_type,
    fw,
    domicile,
    top_n
):

    # Create test dataframe
    test_df = college_list.copy()

    # Filter based on rank
    test_df = test_df[
        test_df["Student_Rank"] <= student_rank
    ]

    # Add student profile details
    test_df["Branch"] = branch
    test_df["Allotted_Category"] = allotted_category
    test_df["Institute_Type"] = institute_type
    test_df["FW"] = fw
    test_df["Domicile"] = domicile

    # Predict probabilities
    probabilities = loaded_model.predict_proba(test_df)[:, 1]

    # Add probability column
    test_df["Probability"] = probabilities

    # Sort and get top colleges
    top_colleges = (
        test_df.sort_values(
            by="Probability",
            ascending=False
        )
        .head(int(top_n))
        [["Institute_Name", "Branch", "Probability"]]
        .reset_index(drop=True)
    )

    # ==========================================
    # Create Probability Chart
    # ==========================================
    sns.set_style("darkgrid")

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.barplot(
        data=top_colleges,
        x="Probability",
        y="Institute_Name",
        ax=ax
    )

    # Add labels on bars
    for i, value in enumerate(top_colleges["Probability"]):
        ax.text(
            value + 0.005,
            i,
            f"{value*100:.1f}%",
            va="center"
        )

    ax.set_title(
        "Top College Predictions",
        fontsize=16,
        pad=15
    )

    ax.set_xlabel(
        "Admission Probability",
        fontsize=12
    )

    ax.set_ylabel("")

    plt.tight_layout()

    # ==========================================
    # Format output dataframe
    # ==========================================
    display_df = top_colleges.copy()

    display_df["Probability"] = (
        display_df["Probability"] * 100
    ).round(2).astype(str) + "%"

    return display_df, fig


# ==========================================
# Gradio Dark Theme
# ==========================================
dark_theme = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="slate",
    neutral_hue="slate"
).set(
    body_background_fill="#0f172a",
    block_background_fill="#1e293b",
    block_border_width="1px",
    block_border_color="#334155",
    input_background_fill="#111827",
)

# ==========================================
# Gradio UI
# ==========================================
with gr.Blocks(
    theme=dark_theme,
    title="College Predictor"
) as demo:

    gr.Markdown(
        """
        # 🎓 College Predictor
        
        Predict your chances of getting colleges
        based on your rank and profile.
        """
    )

    with gr.Row():

        # ==========================================
        # Left Column - Inputs
        # ==========================================
        with gr.Column(scale=1):

            student_rank = gr.Number(
                label="Student Rank",
                value=700000
            )

            branch = gr.Textbox(
                label="Branch",
                value="",
                placeholder="Example: CSE, IT, PCT"
            )

            allotted_category = gr.Textbox(
                label="Allotted Category",
                value="UR/X/OP"
            )

            institute_type = gr.Textbox(
                label="Institute Type",
                value=""
            )

            fw = gr.Textbox(
                label="FW",
                value=""
            )

            domicile = gr.Textbox(
                label="Domicile",
                value=""
            )

            top_n = gr.Slider(
                minimum=1,
                maximum=50,
                value=10,
                step=1,
                label="Number of Top Colleges"
            )

            predict_btn = gr.Button(
                "🚀 Predict Colleges",
                variant="primary"
            )

        # ==========================================
        # Right Column - Outputs
        # ==========================================
        with gr.Column(scale=2):

            output_table = gr.Dataframe(
                label="Top Predicted Colleges",
                interactive=False
            )

            output_plot = gr.Plot(
                label="Probability Chart"
            )

    # ==========================================
    # Button Action
    # ==========================================
    predict_btn.click(
        fn=predict_colleges,
        inputs=[
            student_rank,
            branch,
            allotted_category,
            institute_type,
            fw,
            domicile,
            top_n
        ],
        outputs=[
            output_table,
            output_plot
        ]
    )

# ==========================================
# Launch App
# ==========================================
demo.launch(
    server_name="0.0.0.0",
    server_port=7860
)