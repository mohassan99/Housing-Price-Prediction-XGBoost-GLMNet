# Step 0: Load necessary libraries
###########################################
# Step 0: Load necessary libraries

library(glmnet)
library(xgboost)
library(fastDummies)

###########################################
# Step 1: Preprocess training data
#         and fit two models
#

preprocess <- function(train, remove.var, winsor.vars) {
  # Remove columns
  train.x <- train[, !colnames(train) %in% remove.var]
  
  # Set Garage year to 0
  train.x$Garage_Yr_Blt[is.na(train.x$Garage_Yr_Blt)] = 0
  
  # Winsorsize some columns
  quan.value <- 0.95
  for(var in winsor.vars){
    tmp <- train.x[, var]
    myquan <- quantile(tmp, probs = quan.value, na.rm = TRUE)
    tmp[tmp > myquan] <- myquan
    train.x[, var] <- tmp
  }
  
  # Drop categorical vars in this function. Deal with them otuside of it.
  categorical.vars <- colnames(train.x)[
    which(sapply(train.x,
                 function(x) mode(x)=="character"))]
  train.matrix <- train.x[, !colnames(train.x) %in% categorical.vars, 
                          drop=FALSE]
  
  n.train <- nrow(train.matrix)
  return(list("matrix" = train.matrix))
}

remove.var.glmnet <- c('Street', 'Utilities', 'Condition_2', 'Roof_Matl', 'Heating', 'Pool_QC', 'Misc_Feature', 'Low_Qual_Fin_SF', 'Pool_Area', 'Longitude','Latitude','PID','Sale_Price')
remove.var.xgb <- c('PID','Sale_Price')
winsor.vars.glmnet <- c("Lot_Frontage", "Lot_Area", "Mas_Vnr_Area", "BsmtFin_SF_2", "Bsmt_Unf_SF", "Total_Bsmt_SF", "Second_Flr_SF", 'First_Flr_SF', "Gr_Liv_Area", "Garage_Area", "Wood_Deck_SF", "Open_Porch_SF", "Enclosed_Porch", "Three_season_porch", "Screen_Porch", "Misc_Val")

train = read.csv("train.csv", stringsAsFactors = FALSE)
train.y <- log(train$Sale_Price)

categorical.vars <- colnames(train)[
  which(sapply(train,
               function(x) mode(x)=="character"))]

train.glmnet <- preprocess(train, remove.var.glmnet, winsor.vars.glmnet)
train.xgb <- preprocess(train, remove.var.xgb, NULL)

colnames(train.glmnet$matrix)
# 31 variables
colnames(train.xgb$matrix)
# 35 variables

test <- read.csv("test.csv")

# Preprocess, same as training but with explicit levels
test.glmnet <- preprocess(test, remove.var.glmnet, winsor.vars.glmnet)
test.xgb <- preprocess(test, remove.var.xgb, NULL)

# now handle categorical variables - 46

train_categorical <-  train[,which(colnames(train) %in% categorical.vars)]
test_categorical <-  test[,which(colnames(test) %in% categorical.vars)]

# if train levels < test levels for a variable, drop that variable
# if train levels > test levels for a variable, keep that variable as 0 

drop_keep_variables <- data.frame(drop = numeric(0),
                                  keep = numeric(0))
for(i in 1:length(categorical.vars)){
  
  varname <- categorical.vars[i]
  var_levels_train <- unique(as.factor(train_categorical[,varname]))
  var_levels_test <- unique(as.factor(test_categorical[,varname]))
  
  if(sum(var_levels_test %in% var_levels_train) != length(var_levels_test)){
    drop_keep_variables[i,1] <- varname
  }
  
  if(sum(var_levels_train %in% var_levels_test) != length(var_levels_train)){
    drop_keep_variables[i,2] <- varname
  }
}

drop_varnames <- unique(drop_keep_variables$drop[!(is.na(drop_keep_variables$drop))])
keep_varnames <- unique(drop_keep_variables$keep[!(is.na(drop_keep_variables$keep))])

train_categorical <- train_categorical[,which(!(colnames(train_categorical) %in% drop_varnames))]
test_categorical <- test_categorical[,which(!(colnames(test_categorical) %in% drop_varnames))]

train_categorical_remain <- train_categorical[,which(!(colnames(train_categorical) %in% keep_varnames))]
test_categorical_remain <- test_categorical[,which(!(colnames(test_categorical) %in% keep_varnames))]

train_categorical_remain <- dummy_cols(train_categorical_remain)
test_categorical_remain <- dummy_cols(test_categorical_remain)

train_categorical_modify <- train_categorical[,which((colnames(train_categorical) %in% keep_varnames))]
train_categorical_modify <- dummy_cols(train_categorical_modify)
test_categorical_modify <- test_categorical[,which((colnames(test_categorical) %in% keep_varnames))]
test_categorical_modify <- dummy_cols(test_categorical_modify)
categorical.vars <- colnames(train_categorical_modify)[
  which(sapply(train_categorical_modify,
               function(x) mode(x)=="character"))]
train_categorical_modify <- train_categorical_modify[, !colnames(train_categorical_modify) %in% categorical.vars, 
                                       drop=FALSE]
test_categorical_modify <- test_categorical_modify[, !colnames(test_categorical_modify) %in% categorical.vars, 
                                     drop=FALSE]

cols_needed <- colnames(train_categorical_modify)[which(!(colnames(train_categorical_modify) %in% colnames(test_categorical_modify)))]
cols_needed <- train_categorical_modify[,which(colnames(train_categorical_modify) %in% cols_needed)]
cols_needed[,] <- 0 
cols_needed <- cols_needed[1:nrow(test_categorical_modify),]
test_categorical_modify <-  cbind(test_categorical_modify, cols_needed)
test_categorical_modify <-  test_categorical_modify[ , order(names(test_categorical_modify))]
train_categorical_modify <-  train_categorical_modify[ , order(names(train_categorical_modify))]

train_categorical <- cbind(train_categorical_modify, train_categorical_remain)
test_categorical <- cbind(test_categorical_modify, test_categorical_remain)

categorical.vars <- colnames(train_categorical)[
  which(sapply(train_categorical,
               function(x) mode(x)=="character"))]
train_categorical <- train_categorical[, !colnames(train_categorical) %in% categorical.vars, 
                        drop=FALSE]
test_categorical <- test_categorical[, !colnames(test_categorical) %in% categorical.vars, 
                                       drop=FALSE]

train_new <- cbind(data.frame(train.glmnet), train_categorical)
test_new <- cbind(data.frame(test.glmnet), test_categorical)

train_new_xgb <- cbind(data.frame(train.xgb), train_categorical)
test_new_xgb <- cbind(data.frame(test.xgb), test_categorical)


# Train the models
set.seed(1234)

# gmnet
start_time_glmnet <- Sys.time()
cv.out <- cv.glmnet(as.matrix(train_new), train.y, alpha = 0.2)
end_time_glmnet <- Sys.time()
time_glmnet <- end_time_glmnet-start_time_glmnet
time_glmnet
# xgb
start_time_xgb <- Sys.time()
xgb.model <- xgboost(data = as.matrix(train_new_xgb), 
                     label = train.y, max_depth = 6,
                     eta = 0.05, nrounds = 5000,
                     subsample = 0.5,
                     verbose = FALSE)
end_time_xgb <- Sys.time()
time_xgb <- end_time_xgb-start_time_xgb
time_xgb

###########################################
# Step 2: Preprocess test data
#         and output predictions into two files
#

predict.glmnet <- exp(predict(cv.out, s = cv.out$lambda.min, newx = as.matrix(test_new)))
predict.xgb <- exp(predict(xgb.model, newdata = as.matrix(test_new_xgb)))

results.glmnet <- data.frame(test["PID"], predict.glmnet)
results.xgb <- data.frame(test["PID"], predict.xgb)

names(results.glmnet)[2] <- "Sale_Price"
names(results.xgb)[2] <- "Sale_Price"

write.csv(results.glmnet, file = "mysubmission1.txt")
write.csv(results.xgb, file = "mysubmission2.txt")
