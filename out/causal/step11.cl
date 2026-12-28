__kernel void E(__global uchar* data0_1, __global uchar* data1_1, __global uchar* data2_1, __global uchar* data3_1) {
  uchar val0 = (*(data1_1+0));
  uchar val1 = (*(data2_1+0));
  uchar val2 = (*(data3_1+0));
  *(data0_1+0) = ((uchar)(((val0!=((uchar)(0u)))|(val1!=((uchar)(0u)))|(val2!=((uchar)(0u))))));
}