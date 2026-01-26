

rm(list = ls())
require(microbenchmark)

# devtools::build()
# devtools::install(".")
library("testDSLandAST")
devtools::load_all(".")
devtools::load_all(".")

hello()

do_it(3)


data(trees)   # also used in help(lm)
X <- as.matrix(cbind(const=1, trees[, c("Girth", "Height")]))
y <- trees$Volume
linear_regression(X, y, rep(0, 3), tol=1e-12)
coef(lm(y ~ X - 1))  # for comparison


set.seed(1)
n <- 100*8
b0 <- rep(1,n)
b1 <- rep(2,n)
y  <- b0 + b1 * 2
model_expr <- quote( log(y / (1+ b0 * exp(-b1)) ))
# as.list(model_expr)
# as.list(model_expr[[3]])
# as.list(model_expr[[3]][[2]])
# as.list(model_expr[[3]][[2]][[2]])




f <- function()
{
  for(i in 1:10000)
    out <- log(y / (1+ b0 * exp(-b1)))
  return(NULL)
}


fcpp <- function(){
  x <- optimize_dsl(
    expr   = model_expr,
    data = list(y = y),
    params = list(b0 = b0, b1 = b1),
    n_iter = 10000
  )
  return(NULL)

}

cat(
  eval(model_expr)[1],
  optimize_dsl(
    expr   = model_expr,
    data = list(y = y),
    params = list(b0 = b0, b1 = b1),
    n_iter = 1
  )[1]
)

microbenchmark::microbenchmark(f(), fcpp(), times = 10)


rcppeigen_hello_world()


