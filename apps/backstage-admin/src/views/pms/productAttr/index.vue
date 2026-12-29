<script setup lang="ts">
import { computed, ref, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { getProductAttributeCategoryListAPI, productAttributeCategoryCreateAPI, productAttributeCategoryDeleteById, productAttributeCategoryUpdateAPI } from '@/apis/productAttrCate'
import { Tickets } from '@element-plus/icons-vue'
import type { FormInstance } from 'element-plus'
import type { PageParam } from '@/types/common'
import type { PmsProductAttributeCategory } from '@/types/productAttr'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()
const router = useRouter()
const listQuery = ref<PageParam>({
  pageNum: 1,
  pageSize: 10
})
const list = ref<PmsProductAttributeCategory[]>([])
const total = ref(0)
const listLoading = ref(true)
const getList = async () => {
  listLoading.value = true
  try {
    const response = await getProductAttributeCategoryListAPI(listQuery.value)
    listLoading.value = false
    list.value = response.data.list
    total.value = response.data.total
  } catch (error: unknown) {
    console.error('Failed to load product attribute categories:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    listLoading.value = false
  }
}
onMounted(() => {
  getList()
})
const productAttrCate = ref<PmsProductAttributeCategory>({
  name: ''
})
const dialogVisible = ref(false)
const isEdit = ref(false)
const dialogTitle = computed(() => t(isEdit.value ? 'pms.productAttr.editCategory' : 'pms.productAttr.addCategory'))
const dialogLoading = ref(false)
const productAttrCatForm = ref<FormInstance>()
const rules = computed(() => ({
  name: [
    { required: true, message: t('pms.productAttr.categoryNameRequired'), trigger: 'blur' }
  ]
}))
const addProductAttrCate = () => {
  isEdit.value = false
  productAttrCate.value = { name: '' }
  dialogVisible.value = true
}
const handleSizeChange = (val: number) => {
  listQuery.value.pageNum = 1
  listQuery.value.pageSize = val
  getList()
}
const handleCurrentChange = (val: number) => {
  listQuery.value.pageNum = val
  getList()
}
const handleDelete = async (_index: number, row: PmsProductAttributeCategory) => {
  const id = row.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) return ElMessage.warning(t('message.operationFailed'))
  try {
    await ElMessageBox.confirm(t('dialog.confirmDeleteAttribute'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning'
    })
    await productAttributeCategoryDeleteById(id)
    ElMessage.success(t('common.deleteSuccess'))
    await getList()
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to delete product attribute category:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}
const handleUpdate = (_index: number, row: PmsProductAttributeCategory) => {
  if (typeof row.id !== 'number' || !Number.isSafeInteger(row.id) || row.id <= 0) {
    ElMessage.warning(t('message.operationFailed'))
    return
  }
  isEdit.value = true
  productAttrCate.value = { ...row }
  dialogVisible.value = true
}
const getAttrList = (index: number, row: PmsProductAttributeCategory) => {
  router.push({ path: '/pms/productAttrList', query: { cid: row.id, cname: row.name, type: 0 } })
}
const getParamList = (index: number, row: PmsProductAttributeCategory) => {
  router.push({ path: '/pms/productAttrList', query: { cid: row.id, cname: row.name, type: 1 } })
}
const saveProductAttributeCategory = async () => {
  if (isEdit.value) {
    const id = productAttrCate.value.id
    if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) throw new Error('Invalid product attribute category ID')
    await productAttributeCategoryUpdateAPI(id, productAttrCate.value.name)
    ElMessage.success(t('message.modifySuccess'))
    return
  }
  await productAttributeCategoryCreateAPI(productAttrCate.value.name)
  ElMessage.success(t('message.operationSuccess'))
}

const handleConfirm = async () => {
  if (!productAttrCatForm.value || dialogLoading.value) return
  if (!await productAttrCatForm.value.validate().catch(() => false)) return
  dialogLoading.value = true
  try {
    await saveProductAttributeCategory()
    dialogVisible.value = false
    await getList()
  } catch (error: unknown) {
    console.error('Failed to save product attribute category:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    dialogLoading.value = false
  }
}
const handleClose = () => {
  dialogVisible.value = false
}
</script>

<template>
  <div class="app-container">
    <el-card class="operate-container" shadow="never">
      <el-icon class="el-icon-middle">
        <Tickets />
      </el-icon>
      <span>{{ t('role.page.dataList') }}</span>
      <el-button class="btn-add" @click="addProductAttrCate()">
        {{ t('common.add') }}
      </el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="productAttrCateTable" style="width: 100%" :data="list" v-loading="listLoading" border>
        <el-table-column :label="t('common.id')" width="100" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column  :label="t('pms.productAttr.categoryName')" align="center">
          <template #default="scope">{{ scope.row.name }}</template>
        </el-table-column>
        <el-table-column  :label="t('pms.productAttr.attributeCount')" width="200" align="center">
          <template #default="scope">{{ scope.row.attributeCount == null ? 0 : scope.row.attributeCount }}</template>
        </el-table-column>
        <el-table-column  :label="t('pms.productAttr.parameterCount')" width="200" align="center">
          <template #default="scope">{{ scope.row.paramCount == null ? 0 : scope.row.paramCount }}</template>
        </el-table-column>
        <el-table-column  :label="t('pms.productAttr.settings')" width="200" align="center">
          <template #default="scope">
            <el-button size="small" @click="getAttrList(scope.$index, scope.row as PmsProductAttributeCategory)">{{ t('product.attrList') }}
            </el-button>
            <el-button size="small" @click="getParamList(scope.$index, scope.row as PmsProductAttributeCategory)">{{ t('product.paramList') }}
            </el-button>
          </template>
        </el-table-column>
        <el-table-column  :label="t('pms.productAttr.actions')" width="200" align="center">
          <template #default="scope">
            <el-button size="small" @click="handleUpdate(scope.$index, scope.row as PmsProductAttributeCategory)">{{ t('common.edit') }}
            </el-button>
            <el-button size="small" type="danger" @click="handleDelete(scope.$index, scope.row as PmsProductAttributeCategory)">{{ t('common.delete') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <div class="pagination-container">
      <el-pagination background @size-change="handleSizeChange" @current-change="handleCurrentChange"
        layout="total, sizes,prev, pager, next,jumper" :page-size="listQuery.pageSize" :page-sizes="[5, 10, 15]"
        v-model:current-page="listQuery.pageNum" :total="total">
      </el-pagination>
    </div>
    <el-dialog class="responsive-dialog" :title="dialogTitle" v-model="dialogVisible" :before-close="handleClose" width="min(640px, calc(100vw - 32px))">
      <el-form ref="productAttrCatForm" :model="productAttrCate" :rules="rules" label-width="120px">
        <el-form-item  :label="t('pms.productAttr.categoryName')" prop="name">
          <el-input v-model="productAttrCate.name" autocomplete="off"></el-input>
        </el-form-item>
      </el-form>
      <template #footer>
        <span class="dialog-footer">
          <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" :loading="dialogLoading" @click="handleConfirm">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
  </div>
</template>

<style rel="stylesheet/scss" lang="scss" scoped>@media (max-width: 768px) {
  :deep(.responsive-dialog .el-form-item) {
    display: flex;
    flex-direction: column;
    align-items: stretch;
  }

  :deep(.responsive-dialog .el-form-item__label) {
    width: 100% !important;
    text-align: left;
  }

  :deep(.responsive-dialog .el-form-item__content) {
    width: 100%;
    margin-left: 0 !important;
  }

  :deep(.responsive-dialog .el-input),
  :deep(.responsive-dialog .el-select),
  :deep(.responsive-dialog .el-input-number) {
    max-width: 100%;
  }
}
</style>
