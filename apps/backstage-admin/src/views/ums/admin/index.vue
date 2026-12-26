<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { dayjs, ElMessage, ElMessageBox } from 'element-plus'
import { Search, Tickets } from '@element-plus/icons-vue'
import { getAdminListAPI, adminRegisterAPI, adminUpdateByIdAPI, adminUpdateStatusByIdAPI, adminDeleteByIdAPI, getRoleByAdminIdAPI, adminRoleUpdateAPI } from '@/apis/admin.ts'
import { getRoleListAllAPI } from '@/apis/role.ts'
import type { UmsAdmin } from '@/types/admin'
import type { PageParam } from '@/types/common'
import type { UmsRole } from '@/types/role'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const listQuery = ref<PageParam>({
  pageNum: 1,
  pageSize: 10,
  keyword: ''
})
const list = ref<UmsAdmin[]>([])
const allRoleList = ref<UmsRole[]>([])
const listLoading = ref(true)
const total = ref(0)
const getList = async () => {
  listLoading.value = true
  try {
    const res = await getAdminListAPI(listQuery.value)
    list.value = res.data.list
    total.value = res.data.total
  } catch (error) {
    console.error('Failed to load admin list:', error)
    ElMessage.error(t('ums.adminManagement.loadListFailed'))
  } finally {
    listLoading.value = false
  }
}
const getAllRoleList = async () => {
  try {
    const response = await getRoleListAllAPI()
    allRoleList.value = response.data
  } catch (error) {
    console.error('Failed to load role list:', error)
    ElMessage.error(t('ums.adminManagement.loadRoleListFailed'))
  }
}

onMounted(() => {
  getList()
  getAllRoleList()
})

const admin = ref<UmsAdmin>({
  username: '',
  password: '',
  status: 1
})
const dialogVisible = ref(false)
const isEdit = ref(false)

const allocDialogVisible = ref(false)
const allocAdminId = ref<number>()
const allocRoleIds = ref<number[]>([])

const getRoleListByAdmin = async (adminId: number) => {
  try {
    const res = await getRoleByAdminIdAPI(adminId)
    const allocRoleList = res.data
    allocRoleIds.value = []
    allocRoleList.forEach((item) => allocRoleIds.value.push(item.id!))
  } catch (error) {
    console.error('Failed to load admin role list:', error)
    ElMessage.error(t('ums.adminManagement.loadAdminRolesFailed'))
  }
}

const handleResetSearch = () => {
  listQuery.value.pageNum = 1
  listQuery.value.keyword = ''
}

const handleSearchList = () => {
  listQuery.value.pageNum = 1
  getList()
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

const handleAdd = () => {
  dialogVisible.value = true
  isEdit.value = false
  admin.value = {
    username: '',
    password: '',
    status: 1
  }
}

const handleStatusChange = async (_index: number, row: UmsAdmin) => {
  try {
    await ElMessageBox.confirm(t('dialog.confirmChangeStatus'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await adminUpdateStatusByIdAPI(row.id!, { status: row.status })
    ElMessage.success(t('message.modifySuccess'))
  } catch (error) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to update status:', error)
      ElMessage.error(t('ums.adminManagement.statusUpdateFailed'))
    }
    await getList()
  }
}

const handleDelete = async (_index: number, row: UmsAdmin) => {
  try {
    await ElMessageBox.confirm(t('dialog.confirmDeleteUser'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await adminDeleteByIdAPI(row.id!)
    ElMessage.success(t('common.deleteSuccess'))
    getList()
  } catch (error) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to delete:', error)
    ElMessage.error(t('ums.adminManagement.deleteFailed'))
  }
}

const handleUpdate = (_index: number, row: UmsAdmin) => {
  dialogVisible.value = true
  isEdit.value = true
  admin.value = Object.assign({}, row)
}

const confirmAdminAction = async () => {
  await ElMessageBox.confirm(t('dialog.confirmAction'), t('dialog.title'), {
    confirmButtonText: t('common.confirm'),
    cancelButtonText: t('common.cancel'),
    type: 'warning'
  })
}

const saveAdmin = async () => {
  if (isEdit.value) {
    await adminUpdateByIdAPI(admin.value.id!, admin.value)
    ElMessage.success(t('message.modifySuccess'))
    return
  }
  await adminRegisterAPI(admin.value)
  ElMessage.success(t('message.operationSuccess'))
}

const handleDialogConfirm = async () => {
  try {
    await confirmAdminAction()
    await saveAdmin()
    dialogVisible.value = false
    getList()
  } catch (error) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to perform operation:', error)
    ElMessage.error(t('ums.adminManagement.saveFailed'))
  }
}

const handleAllocDialogConfirm = async () => {
  try {
    await ElMessageBox.confirm(t('dialog.confirmAction'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await adminRoleUpdateAPI({ adminId: allocAdminId.value!, roleIds: allocRoleIds.value.join(',') })
    ElMessage.success(t('ums.assignSuccess'))
    allocDialogVisible.value = false
  } catch (error) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to assign roles:', error)
    ElMessage.error(t('ums.adminManagement.assignRolesFailed'))
  }
}

const handleSelectRole = (_index: number, row: UmsAdmin) => {
  allocAdminId.value = row.id!
  allocDialogVisible.value = true
  getRoleListByAdmin(allocAdminId.value)
}

const formatDateTime = (time: string) => {
  if (!time) {
    return t('ums.adminManagement.notAvailable')
  }
  return dayjs(time).format('YYYY-MM-DD HH:mm:ss')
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
        <el-button style="float: right" @click="handleSearchList()" type="primary" size="default">
          {{ t('role.page.querySearch') }}
        </el-button>
        <el-button style="float: right; margin-right: 15px" @click="handleResetSearch()" size="default">
          {{ t('common.reset') }}
        </el-button>
      </div>
      <div style="margin-top: 15px">
        <el-form :inline="true" :model="listQuery" size="default" label-width="140px">
          <el-form-item :label="t('role.page.inputSearch')">
            <el-input v-model="listQuery.keyword" class="input-width" :placeholder="t('ums.accountName')" clearable></el-input>
          </el-form-item>
        </el-form>
      </div>
    </el-card>
    <el-card class="operate-container" shadow="never">
      <el-icon class="el-icon-middle">
        <Tickets />
      </el-icon>
      <span>{{ t('role.page.dataList') }}</span>
      <el-button class="btn-add" @click="handleAdd()">
        {{ t('common.add') }}
      </el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="adminTable" :data="list" style="width: 100%;" v-loading="listLoading" border>
        <el-table-column :label="t('common.id')" width="100" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column :label="t('ums.userManagement.username')" align="center">
          <template #default="scope">{{ scope.row.username }}</template>
        </el-table-column>
        <el-table-column :label="t('ums.userManagement.nickname')" align="center">
          <template #default="scope">{{ scope.row.nickName }}</template>
        </el-table-column>
        <el-table-column :label="t('ums.userManagement.email')" align="center">
          <template #default="scope">{{ scope.row.email }}</template>
        </el-table-column>
        <el-table-column :label="t('ums.userManagement.createdAt')" width="160" align="center">
          <template #default="scope">{{ formatDateTime(scope.row.createTime) }}</template>
        </el-table-column>
        <el-table-column :label="t('ums.adminManagement.lastLogin')" width="160" align="center">
          <template #default="scope">{{ formatDateTime(scope.row.loginTime) }}</template>
        </el-table-column>
        <el-table-column :label="t('ums.userManagement.status')" width="140" align="center">
          <template #default="scope">
            <el-switch @change="handleStatusChange(scope.$index, scope.row as UmsAdmin)" :active-value="1" :inactive-value="0"
              v-model="scope.row.status">
            </el-switch>
          </template>
        </el-table-column>
        <el-table-column :label="t('ums.userManagement.actions')" width="180" align="center">
          <template #default="scope">
            <el-button size="small" type="primary" link @click="handleSelectRole(scope.$index, scope.row as UmsAdmin)">{{ t('ums.assignRoles') }}
            </el-button>
            <el-button size="small" type="primary" link @click="handleUpdate(scope.$index, scope.row as UmsAdmin)">
              {{ t('common.edit') }}
            </el-button>
            <el-button size="small" type="primary" link @click="handleDelete(scope.$index, scope.row as UmsAdmin)">{{ t('common.delete') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <div class="pagination-container">
      <el-pagination background @size-change="handleSizeChange" @current-change="handleCurrentChange"
        layout="total, sizes,prev, pager, next,jumper" v-model:current-page="listQuery.pageNum"
        :page-size="listQuery.pageSize" :page-sizes="[5, 10, 15]" :total="total">
      </el-pagination>
    </div>
    <el-dialog v-model="dialogVisible" :title="isEdit ? t('ums.adminManagement.editAdmin') : t('ums.adminManagement.addAdmin')" width="40%">
      <el-form :model="admin" label-width="150px" size="default">
        <el-form-item :label="t('ums.userManagement.username')">
          <el-input v-model="admin.username" style="width: 250px"></el-input>
        </el-form-item>
        <el-form-item :label="t('ums.userManagement.nickname')">
          <el-input v-model="admin.nickName" style="width: 250px"></el-input>
        </el-form-item>
        <el-form-item :label="t('ums.userManagement.email')">
          <el-input v-model="admin.email" style="width: 250px"></el-input>
        </el-form-item>
        <el-form-item :label="t('ums.adminManagement.password')" v-if="!isEdit">
          <el-input v-model="admin.password" type="password" style="width: 250px"></el-input>
        </el-form-item>
        <el-form-item :label="t('ums.adminManagement.remark')">
          <el-input v-model="admin.note" type="textarea" :rows="5" style="width: 250px"></el-input>
        </el-form-item>
        <el-form-item :label="t('ums.adminManagement.enabled')">
          <el-radio-group v-model="admin.status">
            <el-radio :label="1">{{ t('ums.adminManagement.yes') }}</el-radio>
            <el-radio :label="0">{{ t('ums.adminManagement.no') }}</el-radio>
          </el-radio-group>
        </el-form-item>
      </el-form>
      <template #footer>
        <span class="dialog-footer">
          <el-button @click="dialogVisible = false" size="default">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" @click="handleDialogConfirm()" size="default">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
    <el-dialog :title="t('ums.assignRoles')" v-model="allocDialogVisible" width="30%">
      <el-select v-model="allocRoleIds" multiple :placeholder="t('ums.adminManagement.selectRole')" size="default" style="width: 80%">
        <el-option v-for="item in allRoleList" :key="item.id" :label="item.name" :value="item.id!">
        </el-option>
      </el-select>
      <template #footer>
        <span class="dialog-footer">
          <el-button @click="allocDialogVisible = false" size="default">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" @click="handleAllocDialogConfirm()" size="default">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped></style>
