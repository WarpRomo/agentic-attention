__kernel void E_32768_32_4(__global uchar* data0_4194304) {
  int gidx0 = get_group_id(0); /* 32768 */
  int lidx0 = get_local_id(0); /* 32 */
  int alu0 = ((gidx0<<7)+(lidx0<<2));
  *(data0_4194304+(alu0+1)) = ((uchar)(1u));
  *(data0_4194304+(alu0+2)) = ((uchar)(1u));
  *(data0_4194304+(alu0+3)) = ((uchar)(1u));
  *(data0_4194304+alu0) = ((uchar)(1u));
}