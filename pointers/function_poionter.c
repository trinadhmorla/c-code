#include <stdio.h>
#include <stdlib.h>

int add(int i, int j){
	return i+j;}
int sub(int i, int j){
	return i-j;}

typedef int (*binary_ops)(int, int);
int apply (binary_ops op, int x, int y){
	return op(x,y);
}
binary_ops pick_op(char c){
	switch(c){
		case '+' : return add;
		case '-' : return sub;
		default : return NULL;
	}
}

binary_ops ops[2] = {add, sub};
const char *names[2] = {"add", "sub"};

typedef int (*fib_ptr)(int);

int fib(int i){
	if(i <= 1) return i;
	fib_ptr f = fib;
	return f(i-1) + f(i-2);
}
int cmp_asc(const void *a, const void *b){
	return *(int*)a - *(int*)b;}

int cmp_desc(const void *b, const void *a){
	return *(int*)b - *(int*)a;}


int main(void){
	binary_ops op = add;
	printf("add(3,4) = %d\n", op(3, 4));
	op = sub;
	printf("sub(3,4) = %d\n", op(3, 4));

	printf ("apply sub: %d \n", apply(sub, 1,2));

	binary_ops f = pick_op('+');
	printf("picked +: %d\n", f(5, 6));
	for(int i =0; i<2; i++){
		printf ("%s (6,1) = %d \n", names[i], ops[i](6,2));
	}

	printf("fib(10) - %d \n", fib(10));
	   // Callback
    	int arr[] = {5, 2, 8, 1, 9, 3};
    	int n = sizeof(arr)/sizeof(arr[0]);

    	qsort(arr, n, sizeof(int), cmp_asc);
    	for (int i = 0; i < n; i++) printf("%d ", arr[i]);
    	printf("\n");  // 1 2 3 5 8 9

    	qsort(arr, n, sizeof(int), cmp_desc);
    	for (int i = 0; i < n; i++) printf("%d ", arr[i]);
	printf("\n");  // 9 8 5 3 2 1
	return 0;
}
