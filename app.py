            hide_index=True
        )

        required_raw = [
            "Age",
            "Gender",
            "Course",
            "Year",
            "Sem1_Total_Subjects",
            "Sem1_Subjects_Passed",
            "Sem1_Backlogs",
            "Sem1_SGPA",
            "Sem1_Percentage",
            "Sem1_Attendance",
            "Sem2_Total_Subjects",
            "Sem2_Subjects_Passed",
            "Sem2_Backlogs",
            "Sem2_SGPA",
            "Sem2_Percentage",
            "Sem2_Attendance",
            "Previous_Backlogs",
            "Fees_Status"
        ]

        missing = [
            col for col in required_raw
            if col not in uploaded_df.columns
        ]

        if missing:
            st.error(
                f"Missing {len(missing)} required SPPU columns."
            )

            with st.expander("Show missing columns"):
                for col in missing:
                    st.write("• " + col)

        else:

            if st.button(
                "🤖 ANALYZE ALL STUDENTS",
                type="primary",
                use_container_width=True
            ):

                try:

                    prediction_rows = []

                    for _, row in uploaded_df.iterrows():

                        raw_row = pd.DataFrame([{
                            col: row[col]
                            for col in required_raw
                        }])

                        prediction_rows.append(
                            encode_input(raw_row).iloc[0]
                        )

                    prediction_input = pd.DataFrame(
                        prediction_rows,
                        columns=feature_names
                    )

                    probabilities = []

                    for i in range(len(prediction_input)):
                        probabilities.append(
                            get_risk_probability(
                                prediction_input.iloc[[i]]
                            )
                        )

                    probabilities = pd.Series(probabilities)

                except Exception as e:
                    st.error(
                        "Bulk prediction failed. Please check "
                        "the CSV values and categorical labels."
                    )
                    st.exception(e)
                    st.stop()

                results = uploaded_df.copy()

                results["At-Risk Probability (%)"] = (
                    probabilities.values * 100
                ).round(2)

                results["Risk Level"] = pd.cut(
                    probabilities,
                    bins=[-0.01, 0.40, 0.70, 1.01],
                    labels=[
                        "🟢 Low",
                        "🟡 Medium",
                        "🔴 High"
                    ]
                )

                high = int((probabilities >= .70).sum())
                medium = int(
                    ((probabilities >= .40) &
                     (probabilities < .70)).sum()
                )
                low = int((probabilities < .40).sum())

                st.divider()

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Total Students", len(results))
                c2.metric("🔴 High Risk", high)
                c3.metric("🟡 Medium Risk", medium)
                c4.metric("🟢 Low Risk", low)

                chart_df = pd.DataFrame({
                    "Risk Level": ["High", "Medium", "Low"],
                    "Students": [high, medium, low]
                })

                fig = px.bar(
                    chart_df,
                    x="Risk Level",
                    y="Students",
                    text="Students",
                    template="plotly_dark"
                )

                fig.update_traces(textposition="outside")

                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                results = results.sort_values(
                    "At-Risk Probability (%)",
                    ascending=False
                )

                st.markdown(
                    '<div class="section-title">🚨 Students Requiring Attention</div>',
                    unsafe_allow_html=True
                )

                id_column = None

                if "Student_ID" in results.columns:
                    id_column = "Student_ID"

                display_columns = []

                if id_column:
