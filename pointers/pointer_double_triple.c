#include<stdio.h>
#include <stddef.h>

#include <stdlib.h>


void alloc_array(int **out, int n){
	*out = malloc(n * sizeof(int));
	for(int i=0; i<n; i++)
		(*out)[i] = i * i;
}

void alloc_2d(int ***out , int r, int c){
	*out = malloc(r * sizeof(int));
	for(int i =0; i<r; i++){
		(*out)[i] = malloc(sizeof(int) * c);
		for(int j=0; j<c; j++)
			(*out)[i][j] = i*c +j;
	}
}
void free_2d(int ***out, int r){
	for(int i =0; i<r ; i++)
		free((*out)[i]);
	free(*out);
	*out = NULL;
}



int main(void) {
    // Double pointer — 1D dynamic array
    int *arr = NULL;
    alloc_array(&arr, 5);
    for (int i = 0; i < 5; i++)
        printf("%d ", arr[i]);  // 0 1 4 9 16
    printf("\n");
    free(arr);

    // Triple pointer — 2D dynamic array
    int **mat = NULL;
    alloc_2d(&mat, 3, 4);

    printf("mat[2][3] = %d\n", mat[2][3]);   // 11
    printf("via ptr arith: %d\n", *(*(mat+2)+3)); // 11

    free_2d(&mat, 3);
    printf("mat after free: %p\n", (void *)mat); // (nil)
						 // 

    return 0;
}
