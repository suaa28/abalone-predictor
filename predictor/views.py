
from django.shortcuts import render
from .forms import AbaloneForm
from .ml_service import predict_age


def home(request):
    result = None
    error = None

    if request.method == "POST":
        form = AbaloneForm(request.POST)

        if form.is_valid():
            data = form.cleaned_data

            values = [
                data["length"],
                data["diameter"],
                data["height"],
                data["whole_weight"],
                data["shucked_weight"],
                data["viscera_weight"],
                data["shell_weight"],
            ]

            try:
                rings, age = predict_age(
                    values,
                    data["model_choice"]
                )

                result = {
                    "rings": rings,
                    "age": age,
                }

            except Exception as e:
                error = str(e)

    else:
        form = AbaloneForm()

    return render(
        request,
        "predictor/home.html",
        {
            "form": form,
            "result": result,
            "error": error,
        }
    )
