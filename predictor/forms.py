from django import forms


class AbaloneForm(forms.Form):

    length = forms.FloatField(
        label="Length (mm)",
        min_value=0
    )

    diameter = forms.FloatField(
        label="Diameter (mm)",
        min_value=0
    )

    height = forms.FloatField(
        label="Height (mm)",
        min_value=0
    )

    whole_weight = forms.FloatField(
        label="Whole Weight (g)",
        min_value=0
    )

    shucked_weight = forms.FloatField(
        label="Shucked Weight (g)",
        min_value=0
    )

    viscera_weight = forms.FloatField(
        label="Viscera Weight (g)",
        min_value=0
    )

    shell_weight = forms.FloatField(
        label="Shell Weight (g)",
        min_value=0
    )

    model_choice = forms.ChoiceField(
        label="Prediction Model",
        choices=[
            ("linear", "Linear Regression"),
            ("forest", "Random Forest"),
        ]
    )