<script lang="ts" setup>
defineOptions({
  name: 'AppMain'
})
</script>

<template>
  <main class="app-main">
    <router-view v-slot="{ Component }">
      <transition name="fade" mode="out-in">
        <component :is="Component" />
      </transition>
    </router-view>
  </main>
</template>
