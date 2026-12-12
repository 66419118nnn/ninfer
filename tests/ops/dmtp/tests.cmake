ninfer_add_test(ninfer_dmtp_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dmtp.cu"
  LIBRARIES ninfer_core ninfer_ops)
set_tests_properties(ninfer_dmtp_test PROPERTIES LABELS "ops" SKIP_RETURN_CODE 77)
