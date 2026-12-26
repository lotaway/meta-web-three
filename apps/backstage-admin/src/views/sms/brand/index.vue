<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { Search, Tickets } from '@element-plus/icons-vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { getHomeBrandListAPI, homeBrandUpdateRecommendStatusAPI, homeBrandDeleteByIdsAPI, homeBrandCreateAPI, homeBrandUpdateSortAPI } from '@/apis/homeBrand'
import { getBrandListAPI } from '@/apis/brand'
import type { HomeBrandQueryParam, SmsHomeBrand } from '@/types/homeBrand'
import type { PmsBrand } from '@/types/brand'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const listQuery = ref<HomeBrandQueryParam>({
  pageNum: 1,
  pageSize: 10,
})
const list = ref<SmsHomeBrand[]>([])
const total = ref<number>(0)
const listLoading = ref(false)
const getList = async () => {
  listLoading.value = true
  try {
    const res = await getHomeBrandListAPI(listQuery.value)
    listLoading.value = false
    list.value = res.data.list
    total.value = res.data.total
  } catch (error) {
    listLoading.value = false
    console.error('Failed to load list:', error)
    ElMessage.error(t('promotion.loadFailed'))
  }
}

onMounted(() => {
  getList()
})

const multipleSelection = ref<SmsHomeBrand[]>([])

const recommendOptions = ref([
  {
    label: t('promotion.notRecommended'),
    value: 0
  },
  {
    label: t('promotion.recommended'),
    value: 1
  }
])

const operates = ref([
  {
    label: t('promotion.setRecommended'),
    value: 0
  },
  {
    label: t('promotion.cancelRecommendation'),
    value: 1
  },
  {
    label: t('common.delete'),
    value: 2
  }
])
const operateType = ref<number>()

const selectDialogVisible = ref(false)
const dialogData = ref({
  list: [] as PmsBrand[],
  total: 0,
  multipleSelection: [] as PmsBrand[],
  listQuery: {
    keyword: '',
    showStatus: 1,
    pageNum: 1,
    pageSize: 5
  }
})
const getDialogList = async () => {
  try {
    const res = await getBrandListAPI(dialogData.value.listQuery)
    dialogData.value.list = res.data.list
    dialogData.value.total = res.data.total
  } catch (error) {
    console.error('Failed to load dialog list:', error)
    ElMessage.error(t('promotion.loadFailed'))
  }
}

const sortDialogVisible = ref(false)
const sortDialogData = ref({ sort: 0, id: 0 })

const handleResetSearch = () => {
  listQuery.value = {
    pageNum: 1,
    pageSize: 10,
  }
}

const handleSearchList = async () => {
  listQuery.value.pageNum = 1
  await getList()
}

const handleSelectionChange = (val: SmsHomeBrand[]) => {
  multipleSelection.value = val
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

const handleRecommendStatusStatusChange = async (index: number, row: SmsHomeBrand) => {
  await updateRecommendStatusStatus([row.id!], row.recommendStatus!)
}

const handleDelete = async (index: number, row: SmsHomeBrand) => {
  await deleteBrand([row.id!])
}

const batchOperateHandlers: Record<number, (ids: number[]) => Promise<void>> = {
  0: ids => updateRecommendStatusStatus(ids, 1),
  1: ids => updateRecommendStatusStatus(ids, 0),
  2: ids => deleteBrand(ids)
}

const handleBatchOperate = async () => {
  if (multipleSelection.value.length < 1) {
    ElMessage.warning({
      message: t('promotion.selectRecord'),
      duration: 1000
    })
    return
  }
  const handler = batchOperateHandlers[operateType.value as number]
  if (!handler) {
    ElMessage.warning({
      message: t('promotion.selectBatchOperation'),
      duration: 1000
    })
    return
  }
  await handler(multipleSelection.value.map(item => item.id!))
}

const handleSelectBrand = () => {
  selectDialogVisible.value = true
  dialogData.value.listQuery.keyword = ''
  getDialogList()
}

const handleSelectSearch = () => {
  getDialogList()
}

const handleDialogSizeChange = (val: number) => {
  dialogData.value.listQuery.pageNum = 1
  dialogData.value.listQuery.pageSize = val
  getDialogList()
}

const handleDialogCurrentChange = (val: number) => {
  dialogData.value.listQuery.pageNum = val
  getDialogList()
}

const handleDialogSelectionChange = (val: PmsBrand[]) => {
  dialogData.value.multipleSelection = val
}

const buildHomeBrandList = (): SmsHomeBrand[] => dialogData.value.multipleSelection.map(item => ({
  brandId: item.id!,
  brandName: item.name
}))

const confirmAddHomeBrand = () => ElMessageBox.confirm(t('dialog.confirmAdd'), t('dialog.title'), {
  confirmButtonText: t('common.confirm'),
  cancelButtonText: t('common.cancel'),
  type: 'warning'
})

const handleSelectDialogConfirm = async () => {
  if (dialogData.value.multipleSelection.length < 1) {
    ElMessage.warning({ message: t('promotion.selectRecord'), duration: 1000 })
    return
  }
  try {
    await confirmAddHomeBrand()
    await homeBrandCreateAPI(buildHomeBrandList())
    selectDialogVisible.value = false
    dialogData.value.multipleSelection = []
    await getList()
    ElMessage.success({ type: 'success', message: t('promotion.addSuccess') })
  } catch (error) {
    if (error !== 'cancel') {
      console.error('Failed to confirm operation:', error)
      ElMessage.error(t('promotion.addFailed'))
    }
  }
}

const handleEditSort = (index: number, row: SmsHomeBrand) => {
  sortDialogVisible.value = true
  sortDialogData.value.sort = row.sort!
  sortDialogData.value.id = row.id!
}

const confirmChangeSort = () => ElMessageBox.confirm(t('dialog.confirmChangeSort'), t('dialog.title'), {
  confirmButtonText: t('common.confirm'),
  cancelButtonText: t('common.cancel'),
  type: 'warning'
})

const handleUpdateSort = async () => {
  if (!sortDialogData.value.id) return
  try {
    await confirmChangeSort()
    await homeBrandUpdateSortAPI(sortDialogData.value)
    sortDialogVisible.value = false
    await getList()
    ElMessage.success({
      type: 'success',
      message: t('promotion.updateSuccess')
    })
  } catch (error) {
    if (error !== 'cancel') {
      console.error('Failed to update sort order:', error)
      ElMessage.error(t('promotion.updateFailed'))
    }
  }
}

const confirmChangeRecommend = () => ElMessageBox.confirm(t('dialog.confirmChangeRecommend'), t('dialog.title'), {
  confirmButtonText: t('common.confirm'),
  cancelButtonText: t('common.cancel'),
  type: 'warning'
})

const updateRecommendStatusStatus = async (ids: number[], status: number) => {
  try {
    await confirmChangeRecommend()
    await homeBrandUpdateRecommendStatusAPI({
      ids: ids.join(','),
      recommendStatus: status
    })
    await getList()
    ElMessage.success({
      type: 'success',
      message: t('promotion.updateSuccess')
    })
  } catch (error) {
    console.error('Failed to update:', error)
    ElMessage.error(t('promotion.updateFailed'))
    await getList()
  }
}

const deleteBrand = async (ids: number[]) => {
  try {
    await ElMessageBox.confirm(t('dialog.confirmDeleteRecommend'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await homeBrandDeleteByIdsAPI({ ids: ids.join(',') })
    await getList()
    ElMessage.success({
      type: 'success',
      message: t('promotion.deleteSuccess')
    })
  } catch (error) {
    if (error !== 'cancel') {
      console.error('Failed to delete operation:', error)
      ElMessage.error(t('promotion.deleteFailed'))
    }
  }
}

const formatRecommendStatus = (status: number) => {
  if (status === 1) {
    return t('promotion.recommended')
  } else {
    return t('promotion.notRecommended')
  }
}
</script>

<template>
  <div class="app-container">
    <el-card class="filter-container" shadow="never">
      <div>
        <el-icon class="el-icon-middle">
          <Search />
        </el-icon>
        <span>{{ t('role.page.filterSearch') }}</span>
        <el-button style="float:right" type="primary" @click="handleSearchList()">
          {{ t('role.page.querySearch') }}
        </el-button>
        <el-button style="float:right;margin-right: 15px" @click="handleResetSearch()">
          {{ t('common.reset') }}
        </el-button>
      </div>
      <div style="margin-top: 15px">
        <el-form :inline="true" :model="listQuery" label-width="140px">
          <el-form-item :label="t('product.brandName')">
            <el-input v-model="listQuery.brandName" :placeholder="t('promotion.brandName')"></el-input>
          </el-form-item>
          <el-form-item :label="t('promotion.recommendStatus')">
            <el-select v-model="listQuery.recommendStatus" :placeholder="t('product.all')" clearable style="width: 150px;">
              <el-option v-for="item in recommendOptions" :key="item.value" :label="item.label" :value="item.value">
              </el-option>
            </el-select>
          </el-form-item>
        </el-form>
      </div>
    </el-card>
    <el-card class="operate-container" shadow="never">
      <el-icon class="el-icon-middle">
        <Tickets />
      </el-icon>
      <span>{{ t('role.page.dataList') }}</span>
      <el-button class="btn-add" @click="handleSelectBrand()">{{ t('promotion.selectBrand') }}</el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="homeBrandTable" :data="list" style="width: 100%;" @selection-change="handleSelectionChange"
        v-loading="listLoading" border>
        <el-table-column type="selection" width="60" align="center"></el-table-column>
        <el-table-column :label="t('common.id')" width="120" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column :label="t('promotion.brandName')" align="center">
          <template #default="scope">{{ scope.row.brandName }}</template>
        </el-table-column>
        <el-table-column :label="t('promotion.recommendStatus')" width="200" align="center">
          <template #default="scope">
            <el-switch @change="handleRecommendStatusStatusChange(scope.$index, scope.row as SmsHomeBrand)" :active-value="1"
              :inactive-value="0" v-model="scope.row.recommendStatus">
            </el-switch>
          </template>
        </el-table-column>
        <el-table-column :label="t('promotion.sort')" width="160" align="center">
          <template #default="scope">{{ scope.row.sort }}</template>
        </el-table-column>
        <el-table-column :label="t('promotion.status')" width="160" align="center">
          <template #default="scope">{{ formatRecommendStatus(scope.row.recommendStatus) }}</template>
        </el-table-column>
        <el-table-column :label="t('common.operations')" width="180" align="center">
          <template #default="scope">
            <el-button size="small" type="primary" link @click="handleEditSort(scope.$index, scope.row as SmsHomeBrand)">{{ t('promotion.setSort') }}
            </el-button>
            <el-button size="small" type="primary" link @click="handleDelete(scope.$index, scope.row as SmsHomeBrand)">{{ t('common.delete') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <div class="batch-operate-container">
      <el-select v-model="operateType" :placeholder="t('promotion.batchOperation')">
        <el-option v-for="item in operates" :key="item.value" :label="item.label" :value="item.value">
        </el-option>
      </el-select>
      <el-button style="margin-left: 20px" class="search-button" @click="handleBatchOperate()" type="primary">
        {{ t('common.confirm') }}
      </el-button>
    </div>
    <div class="pagination-container">
      <el-pagination background @size-change="handleSizeChange" @current-change="handleCurrentChange"
        layout="total, sizes,prev, pager, next,jumper" :page-size="listQuery.pageSize" :page-sizes="[5, 10, 15]"
        v-model:current-page="listQuery.pageNum" :total="total">
      </el-pagination>
    </div>
    <el-dialog :title="t('promotion.selectBrand')" v-model="selectDialogVisible" width="40%">
      <el-input v-model="dialogData.listQuery.keyword" style="width: 250px;margin-bottom: 20px" :placeholder="t('promotion.brandNameSearch')">
        <template #append>
          <el-button :icon="Search" @click="handleSelectSearch()"></el-button>
        </template>
      </el-input>
      <el-table :data="dialogData.list" @selection-change="handleDialogSelectionChange" border>
        <el-table-column type="selection" width="60" align="center"></el-table-column>
        <el-table-column :label="t('promotion.brandName')" align="center">
          <template #default="scope">{{ scope.row.name }}</template>
        </el-table-column>
        <el-table-column :label="t('promotion.related')" width="220" align="center">
          <template #default="scope">
            {{ t('product.product') }}<span class="color-main">{{ scope.row.productCount }}</span>
            {{ t('product.review') }}<span class="color-main">{{ scope.row.productCommentCount }}</span>
          </template>
        </el-table-column>
      </el-table>
      <div class="pagination-container">
        <el-pagination background @size-change="handleDialogSizeChange" @current-change="handleDialogCurrentChange"
          layout="prev, pager, next" v-model:current-page="dialogData.listQuery.pageNum"
          :page-size="dialogData.listQuery.pageSize" :page-sizes="[5, 10, 15]" :total="dialogData.total">
        </el-pagination>
      </div>
      <div style="clear: both;"></div>
      <template #footer>
        <div>
          <el-button size="small" @click="selectDialogVisible = false">{{ t('common.cancel') }}</el-button>
          <el-button size="small" type="primary" @click="handleSelectDialogConfirm()">{{ t('common.confirm') }}</el-button>
        </div>
      </template>
    </el-dialog>
    <el-dialog :title="t('promotion.setSort')" v-model="sortDialogVisible" width="40%">
      <el-form :model="sortDialogData" label-width="150px">
        <el-form-item :label="t('promotion.sort')">
          <el-input v-model="sortDialogData.sort" style="width: 200px"></el-input>
        </el-form-item>
      </el-form>
      <template #footer>
        <span>
          <el-button @click="sortDialogVisible = false" size="small">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" @click="handleUpdateSort" size="small">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped></style>
