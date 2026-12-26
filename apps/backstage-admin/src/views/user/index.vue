<script setup lang="ts">
import { Search, Edit, Delete, Refresh } from '@element-plus/icons-vue'
import { PAGE_SIZE_OPTIONS } from '@/constants'
import type { User } from '@/apis/user'
import { t } from '@/locales'
import { useUserManagement } from './useUserManagement'

const {
  loading,
  statistics,
  query,
  userList,
  userTotal,
  selectedUsers,
  handleSelectionChange,
  dialogVisible,
  dialogTitle,
  userForm,
  userFormRef,
  viewDialogVisible,
  viewUser,
  getStatusTagType,
  getStatusText,
  getUserTypeText,
  handleSearch,
  handleReset,
  handleEdit,
  handleView,
  handleSubmit,
  handleStatusChange,
  handleDelete,
  handleBatchDelete,
  handlePageChange,
  handleSizeChange
} = useUserManagement()
</script>

<template>
  <div class="user-management">
    
    <el-row :gutter="20" class="statistics-row">
      <el-col :span="8">
        <el-card shadow="hover">
          <div class="statistics-card">
            <div class="statistics-value">{{ statistics.totalUsers }}</div>
            <div class="statistics-label">{{ t('ums.userManagement.totalUsers') }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :span="8">
        <el-card shadow="hover">
          <div class="statistics-card">
            <div class="statistics-value">{{ statistics.activeUsers }}</div>
            <div class="statistics-label">{{ t('ums.userManagement.activeUsers') }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :span="8">
        <el-card shadow="hover">
          <div class="statistics-card">
            <div class="statistics-value">{{ statistics.vipUsers }}</div>
            <div class="statistics-label">{{ t('ums.userManagement.vipUsers') }}</div>
          </div>
        </el-card>
      </el-col>
    </el-row>

    
    <el-card class="search-card">
      <el-form :inline="true" :model="query">
        <el-form-item :label="t('ums.userManagement.keyword')">
          <el-input
            v-model="query.keyword"
             :placeholder="t('ums.userManagement.keywordPlaceholder')"
            clearable
            @keyup.enter="handleSearch"
          />
        </el-form-item>
        <el-form-item :label="t('ums.userManagement.email')">
          <el-input
            v-model="query.email"
             :placeholder="t('ums.userManagement.emailPlaceholder')"
            clearable
            @keyup.enter="handleSearch"
          />
        </el-form-item>
        <el-form-item :label="t('ums.userManagement.userType')">
          <el-select v-model="query.typeId"  :placeholder="t('ums.userManagement.selectType')" clearable>
            <el-option :label="t('ums.userManagement.user')" :value="1" />
            <el-option :label="t('ums.userManagement.vip')" :value="2" />
            <el-option :label="t('ums.userManagement.partner')" :value="3" />
            <el-option :label="t('ums.userManagement.admin')" :value="4" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('ums.userManagement.search') }}</el-button>
          <el-button :icon="Refresh" @click="handleReset">{{ t('ums.userManagement.reset') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    
    <div class="actions-row">
      <el-button type="primary" :icon="Plus" @click="handleAdd">Add User</el-button>
      <el-button
        type="danger"
        :icon="Delete"
        :disabled="selectedUsers.length === 0"
        @click="handleBatchDelete"
      >
        {{ t('ums.userManagement.batchDelete') }}
      </el-button>
    </div>

    
    <el-card class="table-card">
      <el-table
        v-loading="loading"
        :data="userList"
        @selection-change="handleSelectionChange"
        stripe
      >
        <el-table-column type="selection" width="55" />
        <el-table-column prop="id"  :label="t('ums.userManagement.id')" width="80" />
        <el-table-column prop="username"  :label="t('ums.userManagement.username')" min-width="120" />
        <el-table-column prop="nickname"  :label="t('ums.userManagement.nickname')" min-width="120" />
        <el-table-column prop="email"  :label="t('ums.userManagement.email')" min-width="180" />
        <el-table-column prop="telephone"  :label="t('ums.userManagement.phone')" min-width="120" />
        <el-table-column prop="typeId"  :label="t('ums.userManagement.type')" width="100">
          <template #default="{ row }">
            {{ getUserTypeText(row.typeId) }}
          </template>
        </el-table-column>
        <el-table-column prop="integration"  :label="t('ums.userManagement.integration')" width="100" />
        <el-table-column prop="growth"  :label="t('ums.userManagement.growth')" width="100" />
        <el-table-column prop="status"  :label="t('ums.userManagement.status')" width="100">
          <template #default="{ row }">
            <el-tag :type="getStatusTagType(row.status)">
              {{ getStatusText(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="createTime"  :label="t('ums.userManagement.createdAt')" width="180">
          <template #default="{ row }">
            {{ row.createTime ? row.createTime.slice(0, 19) : '-' }}
          </template>
        </el-table-column>
        <el-table-column  :label="t('ums.userManagement.actions')" width="200" fixed="right">
          <template #default="{ row }">
            <el-button link type="primary" size="small" @click="handleView(row as User)">{{ t('ums.userManagement.view') }}</el-button>
            <el-button link type="primary" size="small" @click="handleEdit(row as User)">{{ t('ums.userManagement.edit') }}</el-button>
            <el-button link type="warning" size="small" @click="handleStatusChange(row as User)">
              {{ row.status === 1 ? t('ums.userManagement.deactivate') : t('ums.userManagement.activate') }}
            </el-button>
            <el-button link type="danger" size="small" @click="handleDelete(row as User)">{{ t('ums.userManagement.delete') }}</el-button>
          </template>
        </el-table-column>
      </el-table>

      
      <div class="pagination-container">
        <el-pagination
          v-model:current-page="query.pageNum"
          v-model:page-size="query.pageSize"
          :page-sizes="PAGE_SIZE_OPTIONS"
          :total="userTotal"
          layout="total, sizes, prev, pager, next, jumper"
          @size-change="handleSizeChange"
          @current-change="handlePageChange"
        />
      </div>
    </el-card>

    
    <el-dialog v-model="dialogVisible" :title="dialogTitle" width="600px">
      <el-form ref="userFormRef" :model="userForm" label-width="100px">
        <el-form-item  :label="t('ums.userManagement.username')">
          <el-input v-model="userForm.username" />
        </el-form-item>
        <el-form-item  :label="t('ums.userManagement.nickname')">
          <el-input v-model="userForm.nickname" />
        </el-form-item>
        <el-form-item :label="t('ums.userManagement.email')">
          <el-input v-model="userForm.email" />
        </el-form-item>
        <el-form-item  :label="t('ums.userManagement.phone')">
          <el-input v-model="userForm.telephone" />
        </el-form-item>
        <el-form-item  :label="t('ums.userManagement.avatar')">
          <el-input v-model="userForm.avatar"  :placeholder="t('ums.userManagement.avatarPlaceholder')" />
        </el-form-item>
        <el-form-item  :label="t('ums.userManagement.integration')">
          <el-input-number v-model="userForm.integration" :min="0" />
        </el-form-item>
        <el-form-item  :label="t('ums.userManagement.growth')">
          <el-input-number v-model="userForm.growth" :min="0" />
        </el-form-item>
        <el-form-item  :label="t('ums.userManagement.memberLevel')">
          <el-input-number v-model="userForm.memberLevelId" :min="0" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('ums.userManagement.cancel') }}</el-button>
        <el-button type="primary" @click="handleSubmit">{{ t('ums.userManagement.submit') }}</el-button>
      </template>
    </el-dialog>

    
    <el-dialog v-model="viewDialogVisible"  :title="t('ums.userManagement.userDetails')" width="600px">
      <el-descriptions v-if="viewUser" :column="1" border>
        <el-descriptions-item  :label="t('ums.userManagement.id')">{{ viewUser.id }}</el-descriptions-item>
        <el-descriptions-item  :label="t('ums.userManagement.username')">{{ viewUser.username }}</el-descriptions-item>
        <el-descriptions-item  :label="t('ums.userManagement.nickname')">{{ viewUser.nickname }}</el-descriptions-item>
        <el-descriptions-item  :label="t('ums.userManagement.email')">{{ viewUser.email }}</el-descriptions-item>
        <el-descriptions-item  :label="t('ums.userManagement.phone')">{{ viewUser.telephone }}</el-descriptions-item>
        <el-descriptions-item  :label="t('ums.userManagement.type')">{{ getUserTypeText(viewUser.typeId) }}</el-descriptions-item>
        <el-descriptions-item  :label="t('ums.userManagement.integration')">{{ viewUser.integration }}</el-descriptions-item>
        <el-descriptions-item  :label="t('ums.userManagement.growth')">{{ viewUser.growth }}</el-descriptions-item>
        <el-descriptions-item  :label="t('ums.userManagement.status')">
          <el-tag :type="getStatusTagType(viewUser.status)">
            {{ getStatusText(viewUser.status) }}
          </el-tag>
        </el-descriptions-item>
        <el-descriptions-item  :label="t('ums.userManagement.memberLevelId')">{{ viewUser.memberLevelId }}</el-descriptions-item>
        <el-descriptions-item  :label="t('ums.userManagement.createdAt')">
          {{ viewUser.createTime ? viewUser.createTime.slice(0, 19) : '-' }}
        </el-descriptions-item>
        <el-descriptions-item  :label="t('ums.userManagement.updatedAt')">
          {{ viewUser.updateTime ? viewUser.updateTime.slice(0, 19) : '-' }}
        </el-descriptions-item>
      </el-descriptions>
      <template #footer>
        <el-button @click="viewDialogVisible = false">{{ t('ums.userManagement.close') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.user-management {
  padding: 20px;
}

.statistics-row {
  margin-bottom: 20px;
}

.statistics-card {
  text-align: center;
  padding: 20px;
}

.statistics-value {
  font-size: 32px;
  font-weight: bold;
  color: #409eff;
}

.statistics-label {
  font-size: 14px;
  color: #909399;
  margin-top: 10px;
}

.search-card {
  margin-bottom: 20px;
}

.actions-row {
  margin-bottom: 20px;
}

.table-card {
  min-height: 400px;
}

.pagination-container {
  display: flex;
  justify-content: flex-end;
  margin-top: 20px;
}
</style>