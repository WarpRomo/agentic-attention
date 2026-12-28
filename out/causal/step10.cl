__kernel void r_16_2048(__global uchar* data0_1, __global uchar* data1_32768) {
  uchar buf0[1];
  uchar buf1[1];
  __attribute__ ((aligned (16))) __local uchar buf2[16];
  int lidx0 = get_local_id(0); /* 16 */
  *(buf1+0) = ((uchar)(0u));
  for (int Lidx0 = 0; Lidx0 < 2048; Lidx0++) {
    uchar val0 = (*(data1_32768+((lidx0<<11)+Lidx0)));
    *(buf1+0) = ((uchar)((((*(buf1+0))!=((uchar)(0u)))|(val0!=((uchar)(0u))))));
  }
  *(buf2+lidx0) = ((uchar)(((*(buf1+0))!=((uchar)(0u)))));
  barrier(CLK_LOCAL_MEM_FENCE);
  *(buf0+0) = ((uchar)(0u));
  for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {
    uchar val1 = (*(buf2+Lidx101));
    *(buf0+0) = ((uchar)((((*(buf0+0))!=((uchar)(0u)))|(val1!=((uchar)(0u))))));
  }
  if ((lidx0==0)) {
    *(data0_1+0) = ((uchar)(((*(buf0+0))!=((uchar)(0u)))));
  }
}