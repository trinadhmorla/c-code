#include <stdio.h>
int main(){
	int arr[] = {1,2,3,4,5};
	int *p = arr;
	printf ("%d %d %d \n", arr[1], *(p+1), *p);
	p++;
	printf("after p++ *p = %d \n", *p);
	int mat [2][2] = {{1,2},{3,4}};
	int (*row_ptr)[2] = mat;
	printf("row_ptr[1][2] - %d \n", row_ptr[1][2]);
	printf("(*(*mat)+2) - %d \n",*(*(mat+1)+2) );
}

