
using GLM
using StatsModels
using CategoricalArrays
using DataFrames
using Statistics
using CSV

# ==========================================
# 1. LOAD DATA
# ==========================================

train = CSV.read("train.csv", DataFrame)
test = CSV.read("test.csv", DataFrame)
submission = CSV.read("gender_submission.csv", DataFrame)

test_ids = copy(test.PassengerId)


# ==========================================
# 2. PREPROCESSING
# ==========================================

function preprocess!(train, test)

    # Menghapus baris training dengan missing
    # pada fitur kategorikal dan target
    dropmissing!(train, [
        :Survived, :Pclass, :Sex,
        :SibSp, :Parch, :Embarked
    ])

    # Menghitung median berdasarkan training
    age_median = median(skipmissing(train.Age))
    fare_median = median(skipmissing(train.Fare))

    # Imputasi missing values
    train.Age = coalesce.(train.Age, age_median)
    test.Age = coalesce.(test.Age, age_median)

    train.Fare = coalesce.(train.Fare, fare_median)
    test.Fare = coalesce.(test.Fare, fare_median)

    # Categorical encoding
    train.Sex = categorical(train.Sex)
    test.Sex = categorical(test.Sex)

    train.Embarked = categorical(train.Embarked)
    test.Embarked = categorical(test.Embarked)

    # Menyamakan kategori dengan training
    levels!(test.Sex, levels(train.Sex))
    levels!(test.Embarked, levels(train.Embarked))

    return nothing
end


# ==========================================
# 3. FEATURE SELECTION
# ==========================================

features = [
    :Pclass,
    :Sex,
    :Age,
    :SibSp,
    :Parch,
    :Fare,
    :Embarked
]

preprocess!(train, test)

train = select(train, [:Survived; features])
test = select(test, features)


# ==========================================
# 4. MODEL TRAINING
# ==========================================

function train_model(data)

    formula = @formula(
        Survived ~ Pclass + Sex + Age +
        SibSp + Parch + Fare + Embarked
    )

    model = glm(
        formula,
        data,
        Binomial(),
        LogitLink()
    )

    return model
end

model = train_model(train)


# ==========================================
# 5. PREDICTION
# ==========================================

function predict_class(model, data)

    probabilities = predict(model, data)

    return Int.(probabilities .>= 0.5)
end

y_pred = predict_class(model, test)


# ==========================================
# 6. SUBMISSION
# ==========================================

@assert length(y_pred) == nrow(submission)
@assert test_ids == submission.PassengerId

submission.Survived = y_pred

CSV.write("output.csv", submission)

println("Model training completed!")
println("Prediction completed!")
println("Submission saved to output.csv")

