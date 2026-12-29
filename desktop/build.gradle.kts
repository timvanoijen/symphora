plugins {
    alias(libs.plugins.kotlin.jvm)
    alias(libs.plugins.kotlin.compose)
    alias(libs.plugins.compose)
}

kotlin {
    jvmToolchain(17)
}

dependencies {
    implementation(libs.compose.ui)
    implementation(libs.compose.foundation)
}

compose.desktop {
    application {
        mainClass = "symphora.desktop.MainKt"
    }
}
