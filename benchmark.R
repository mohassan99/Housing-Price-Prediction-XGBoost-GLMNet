test.y <- read.csv("test_y.csv")

pred.1 <- read.csv("mysubmission1.txt")
pred.2 <- read.csv("mysubmission2.txt")
names(test.y)[2] <- "True_Sale_Price"
pred.1 <- merge(pred.1, test.y, by="PID")
pred.2 <- merge(pred.2, test.y, by="PID")
print(sqrt(mean((log(pred.1$Sale_Price) - log(pred.1$True_Sale_Price))^2)))
print(sqrt(mean((log(pred.2$Sale_Price) - log(pred.2$True_Sale_Price))^2)))
